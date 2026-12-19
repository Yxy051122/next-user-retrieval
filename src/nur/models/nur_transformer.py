"""Next-User Retrieval (NUR) Transformer Encoder-Decoder.

Computes dynamic audience hidden states, L2-normalized next-user retrieval vectors,
and (when `exposed_neg_seq` is provided) exposure-interaction logits strictly inside
`forward()` so multi-GPU PyTorch DDP tracks 100% of parameters with full AllReduce overlap.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nur.config import DataConfig, ModelConfig
from nur.models.embeddings import ContentPrefixEncoder, UserRepresentationTower


class NURTransformer(nn.Module):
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

        # 1. Content Prefix Encoder + Transformer Encoder
        self.prefix_encoder = ContentPrefixEncoder(data_cfg, model_cfg)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=model_cfg.n_heads,
            dim_feedforward=model_cfg.d_ff,
            dropout=model_cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=model_cfg.n_enc_layers,
            enable_nested_tensor=False,
        )
        self.enc_norm = nn.LayerNorm(d)

        # 2. User Representation Tower (Sequential UID + Target User Keys)
        self.user_tower = UserRepresentationTower(
            num_users=data_cfg.num_users,
            user_feat_dim=data_cfg.user_feat_dim,
            user_emb_dim=model_cfg.user_emb_dim,
            d_model=d,
            dropout=model_cfg.dropout,
            user_features=user_features,
        )

        # Decoder special tokens & step positional embeddings
        self.bos_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mask_uid_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.step_pos_emb = nn.Embedding(data_cfg.seq_len + 4, d)
        self.dec_in_norm = nn.LayerNorm(d)
        self.dec_in_drop = nn.Dropout(model_cfg.dropout)

        # 3. Causal Transformer Decoder
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=model_cfg.n_heads,
            dim_feedforward=model_cfg.d_ff,
            dropout=model_cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=model_cfg.n_dec_layers,
        )
        self.dec_norm = nn.LayerNorm(d)

        # 4a. Next-User Vector Prediction Head
        self.next_user_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Linear(d, model_cfg.user_emb_dim),
        )

        # 4b. Exposure-Interaction BCE Scoring Head (tightly coupled with pred_vecs)
        self.state_to_emb = nn.Linear(d, model_cfg.user_emb_dim)
        self.bce_mlp = nn.Sequential(
            nn.Linear(model_cfg.user_emb_dim * 3, model_cfg.user_emb_dim),
            nn.GELU(),
            nn.Dropout(model_cfg.dropout),
            nn.Linear(model_cfg.user_emb_dim, 1),
        )
        self.bce_dot_scale = nn.Parameter(torch.tensor(12.0))
        self.bce_bias = nn.Parameter(torch.tensor(-4.0))

    def encode_prefix(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        prefix_tokens = self.prefix_encoder(
            category_id=batch["category_id"],
            subcategory_id=batch["subcategory_id"],
            tag_ids=batch["tag_ids"],
            creator_tier=batch["creator_tier"],
            duration_bucket=batch["duration_bucket"],
            content_dense=batch["content_dense"],
        )
        memory = self.encoder(prefix_tokens)
        return self.enc_norm(memory)

    def build_decoder_inputs(self, pos_user_seq: torch.Tensor) -> torch.Tensor:
        B, L = pos_user_seq.shape
        device = pos_user_seq.device

        bos = self.bos_token.expand(B, 1, -1)
        if L == 1:
            seq_emb = bos
        elif self.model_cfg.use_seq_uid:
            hist_uids = pos_user_seq[:, :-1]
            hist_emb = self.user_tower.get_sequential_embeddings(hist_uids)
            seq_emb = torch.cat([bos, hist_emb], dim=1)
        else:
            masked_hist = self.mask_uid_token.expand(B, L - 1, -1)
            seq_emb = torch.cat([bos, masked_hist], dim=1)

        positions = torch.arange(L, device=device).unsqueeze(0)
        return self.dec_in_drop(self.dec_in_norm(seq_emb + self.step_pos_emb(positions)))

    def score_exposure(
        self,
        hidden_states: torch.Tensor,
        pred_vecs: torch.Tensor,
        cand_user_vecs: torch.Tensor,
    ) -> torch.Tensor:
        C = cand_user_vecs.size(2)
        h_proj = self.state_to_emb(hidden_states).unsqueeze(2).expand(-1, -1, C, -1)
        hadamard = h_proj * cand_user_vecs
        feat = torch.cat([h_proj, cand_user_vecs, hadamard], dim=-1)
        mlp_logit = self.bce_mlp(feat).squeeze(-1)
        dot_logit = (pred_vecs.unsqueeze(2) * cand_user_vecs).sum(dim=-1) * self.bce_dot_scale
        return dot_logit + 0.25 * mlp_logit + self.bce_bias

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        memory = self.encode_prefix(batch)
        pos_user_seq = batch["pos_user_seq"]
        B, L = pos_user_seq.shape
        device = pos_user_seq.device

        dec_in = self.build_decoder_inputs(pos_user_seq)
        if self.model_cfg.causal_mask:
            causal_mask = torch.triu(
                torch.ones((L, L), dtype=torch.bool, device=device), diagonal=1
            )
            hidden = self.decoder(
                tgt=dec_in,
                memory=memory,
                tgt_mask=causal_mask,
                tgt_is_causal=True,
            )
        else:
            hidden = self.decoder(tgt=dec_in, memory=memory)

        hidden = self.dec_norm(hidden)
        pred_raw = self.next_user_head(hidden)
        pred_vecs = F.normalize(pred_raw, dim=-1)

        target_vecs = self.user_tower.get_target_vectors(
            pos_user_seq, stop_grad=self.model_cfg.stop_grad
        )

        result: Dict[str, torch.Tensor] = {
            "memory": memory,
            "hidden_states": hidden,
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
            result["exposure_logits"] = self.score_exposure(hidden, pred_vecs, cand_vecs)

        return result
