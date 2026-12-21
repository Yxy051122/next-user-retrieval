"""Neural baselines for real-world Track C cold-start comparison on KuaiRand."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nur.config import DataConfig, ModelConfig
from nur.models.embeddings import ContentPrefixEncoder, UserRepresentationTower


class TwoTowerMeanPoolModel(nn.Module):
    """Non-autoregressive Two-Tower + Causal Mean-Pool Warmup Baseline.

    - At t = 0: predicts next-user vector purely from Content Prefix Encoder (static Two-Tower).
    - At t >= 1: fuses Content Prefix vector with the causal running mean of previously
      interacted user embeddings (u_0 .. u_{t-1}) through a learned gating MLP.
    - Uses the exact same UserRepresentationTower & stop-gradient target space as NUR
      for a strictly like-for-like comparison.
    """

    def __init__(
        self,
        data_cfg: DataConfig,
        model_cfg: ModelConfig,
        user_features: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        d = model_cfg.d_model
        u_dim = model_cfg.user_emb_dim

        self.prefix_encoder = ContentPrefixEncoder(data_cfg, model_cfg)
        self.content_mlp = nn.Sequential(
            nn.Linear(d * ContentPrefixEncoder.NUM_PREFIX_TOKENS, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(model_cfg.dropout),
            nn.Linear(d, u_dim),
        )
        self.user_tower = UserRepresentationTower(
            num_users=data_cfg.num_users,
            user_feat_dim=data_cfg.user_feat_dim,
            user_emb_dim=u_dim,
            d_model=d,
            dropout=model_cfg.dropout,
            user_features=user_features,
        )
        self.hist_proj = nn.Sequential(
            nn.Linear(u_dim, u_dim),
            nn.LayerNorm(u_dim),
            nn.GELU(),
            nn.Linear(u_dim, u_dim),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(u_dim * 2 + 1, u_dim),
            nn.GELU(),
            nn.Linear(u_dim, u_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(u_dim * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(model_cfg.dropout),
            nn.Linear(d, u_dim),
        )
        self.bce_dot_scale = nn.Parameter(torch.tensor(12.0))
        self.bce_bias = nn.Parameter(torch.tensor(-4.0))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        prefix_tokens = self.prefix_encoder(
            category_id=batch["category_id"],
            subcategory_id=batch["subcategory_id"],
            tag_ids=batch["tag_ids"],
            creator_tier=batch["creator_tier"],
            duration_bucket=batch["duration_bucket"],
            content_dense=batch["content_dense"],
        )
        B = prefix_tokens.size(0)
        pos_user_seq = batch["pos_user_seq"]
        L = pos_user_seq.size(1)
        device = pos_user_seq.device

        content_vec = F.normalize(
            self.content_mlp(prefix_tokens.reshape(B, -1)), dim=-1
        )  # [B, u_dim]
        content_exp = content_vec.unsqueeze(1).expand(B, L, -1)

        target_vecs = self.user_tower.get_target_vectors(
            pos_user_seq, stop_grad=self.model_cfg.stop_grad
        )

        # Strictly causal running mean of historical user vectors: step t uses u_0..u_{t-1}
        u_det = target_vecs.detach()  # [B, L, u_dim]
        zeros = torch.zeros(B, 1, u_det.size(-1), device=device, dtype=u_det.dtype)
        shifted = torch.cat([zeros, u_det[:, :-1, :]], dim=1)  # [B, L, u_dim]
        cumsum = torch.cumsum(shifted, dim=1)
        counts = torch.arange(L, device=device, dtype=u_det.dtype).clamp_min(1.0).view(1, L, 1)
        hist_mean = cumsum / counts
        has_hist = (torch.arange(L, device=device) > 0).to(u_det.dtype).view(1, L, 1).expand(B, L, 1)
        hist_vec = self.hist_proj(hist_mean) * has_hist

        gate = self.gate_mlp(torch.cat([content_exp, hist_vec, has_hist], dim=-1)) * has_hist
        fused = (1.0 - gate) * content_exp + gate * hist_vec
        pred_vecs = F.normalize(
            self.out_proj(torch.cat([fused, content_exp], dim=-1)), dim=-1
        )

        out: Dict[str, torch.Tensor] = {
            "pred_vecs": pred_vecs,
            "target_vecs": target_vecs,
        }
        if "exposed_neg_seq" in batch:
            cand_uids = torch.cat(
                [pos_user_seq.unsqueeze(-1), batch["exposed_neg_seq"]], dim=-1
            )
            cand_vecs = self.user_tower.get_target_vectors(
                cand_uids, stop_grad=self.model_cfg.stop_grad
            )
            dot = (pred_vecs.unsqueeze(2) * cand_vecs).sum(dim=-1)
            out["exposure_logits"] = dot * self.bce_dot_scale + self.bce_bias
        return out
