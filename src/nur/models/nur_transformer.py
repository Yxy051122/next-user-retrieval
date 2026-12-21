"""Next-User Retrieval (NUR) Transformer Encoder-Decoder.

Supports:
  - Content-Prefix Transformer Encoder + Strict Causal Sequential-UID Decoder
  - Optional Engagement-Tier Feedback Conditioning & High-Value Prediction Head
    (for multi-objective short-video / short-drama IAA feeds)
  - True O(1)-per-step Incremental KV-Cache Online Serving (`init_kv_cache` +
    `decode_step_kv_cache`) sharing 100% of weights with exact numerical equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nur.config import DataConfig, ModelConfig
from nur.models.embeddings import ContentPrefixEncoder, UserRepresentationTower


@dataclass
class KVCache:
    """Per-layer attention caches for O(1) incremental online cold-start decoding."""

    memory: torch.Tensor                  # [B, K, d]
    cross_k: List[torch.Tensor]           # n_dec_layers × [B, H, K, dh]
    cross_v: List[torch.Tensor]           # n_dec_layers × [B, H, K, dh]
    self_k: List[Optional[torch.Tensor]]  # n_dec_layers × [B, H, t, dh]
    self_v: List[Optional[torch.Tensor]]  # n_dec_layers × [B, H, t, dh]
    step: int = 0


def _split_in_proj(
    mha: nn.MultiheadAttention,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Split PyTorch MultiheadAttention packed QKV projection weights/biases."""
    w_q, w_k, w_v = mha.in_proj_weight.chunk(3, dim=0)
    if mha.in_proj_bias is not None:
        b_q, b_k, b_v = mha.in_proj_bias.chunk(3, dim=0)
    else:
        b_q = b_k = b_v = None
    return w_q, w_k, w_v, b_q, b_k, b_v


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
            use_seq_uid_table=model_cfg.use_seq_uid_table,
        )

        # Decoder special tokens & step positional embeddings
        self.bos_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mask_uid_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.step_pos_emb = nn.Embedding(max(data_cfg.seq_len + 4, 68), d)
        self.dec_in_norm = nn.LayerNorm(d)
        self.dec_in_drop = nn.Dropout(model_cfg.dropout)

        # Optional engagement-tier feedback embedding (shifted right, strictly causal)
        if model_cfg.use_engagement_tier:
            self.engagement_tier_emb = nn.Embedding(model_cfg.num_engagement_tiers, d)
            nn.init.normal_(self.engagement_tier_emb.weight, mean=0.0, std=0.02)
            self.value_head = nn.Linear(d, 1)
        else:
            self.engagement_tier_emb = None
            self.value_head = None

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

    def build_decoder_inputs(
        self,
        pos_user_seq: torch.Tensor,
        engagement_tier: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L = pos_user_seq.shape
        device = pos_user_seq.device

        bos = self.bos_token.expand(B, 1, -1)
        if L == 1:
            seq_emb = bos
        elif self.model_cfg.use_seq_uid:
            hist_uids = pos_user_seq[:, :-1]
            hist_emb = self.user_tower.get_sequential_embeddings(hist_uids)
            if self.engagement_tier_emb is not None and engagement_tier is not None:
                hist_emb = hist_emb + self.engagement_tier_emb(engagement_tier[:, :-1])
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

    # ------------------------------------------------------------------
    # Incremental O(1)-per-step KV-Cache Online Serving API
    # ------------------------------------------------------------------
    @torch.no_grad()
    def init_kv_cache(self, batch: Dict[str, torch.Tensor]) -> KVCache:
        """Encode Content Prefix once and precompute static cross-attention K/V."""
        memory = self.encode_prefix(batch)  # [B, K, d]
        B, K, d = memory.shape
        H = self.model_cfg.n_heads
        dh = d // H

        cross_k: List[torch.Tensor] = []
        cross_v: List[torch.Tensor] = []
        for layer in self.decoder.layers:
            _, w_k, w_v, _, b_k, b_v = _split_in_proj(layer.multihead_attn)
            ck = F.linear(memory, w_k, b_k).view(B, K, H, dh).transpose(1, 2).contiguous()
            cv = F.linear(memory, w_v, b_v).view(B, K, H, dh).transpose(1, 2).contiguous()
            cross_k.append(ck)
            cross_v.append(cv)

        n_layers = len(self.decoder.layers)
        return KVCache(
            memory=memory,
            cross_k=cross_k,
            cross_v=cross_v,
            self_k=[None] * n_layers,
            self_v=[None] * n_layers,
            step=0,
        )

    @torch.no_grad()
    def decode_step_kv_cache(
        self,
        cache: KVCache,
        prev_user_id: Optional[torch.Tensor] = None,
        prev_tier: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, KVCache]:
        """Advance online cold-start decoder by 1 positive-feedback event in O(1) memory append.

        - At `cache.step == 0` (zero-interaction cold start): pass `prev_user_id=None` -> consumes [BOS].
        - At `cache.step >= 1`: pass `prev_user_id` of shape `[B]` (user u_{t-1}) -> consumes SeqUID(u_{t-1}).

        Returns:
            pred_vec: [B, user_emb_dim] L2-normalized next-user retrieval vector
            hidden:   [B, d_model] final decoder state at step t
            cache:    updated KVCache with step incremented by 1
        """
        t = cache.step
        B = cache.memory.size(0)
        d = self.model_cfg.d_model
        H = self.model_cfg.n_heads
        dh = d // H
        device = cache.memory.device

        if t == 0:
            tok = self.bos_token.expand(B, 1, -1)
        elif self.model_cfg.use_seq_uid:
            assert prev_user_id is not None, "prev_user_id is required for step >= 1"
            tok = self.user_tower.get_sequential_embeddings(prev_user_id).unsqueeze(1)
            if self.engagement_tier_emb is not None and prev_tier is not None:
                tok = tok + self.engagement_tier_emb(prev_tier).unsqueeze(1)
        else:
            tok = self.mask_uid_token.expand(B, 1, -1)

        pos_idx = torch.full((1, 1), t, dtype=torch.long, device=device)
        x = self.dec_in_norm(tok + self.step_pos_emb(pos_idx))  # [B, 1, d]

        for idx, layer in enumerate(self.decoder.layers):
            # 1. Pre-LN Causal Self-Attention with KV-Cache
            x_n1 = layer.norm1(x)
            w_q, w_k, w_v, b_q, b_k, b_v = _split_in_proj(layer.self_attn)
            q = F.linear(x_n1, w_q, b_q).view(B, 1, H, dh).transpose(1, 2)
            k_new = F.linear(x_n1, w_k, b_k).view(B, 1, H, dh).transpose(1, 2)
            v_new = F.linear(x_n1, w_v, b_v).view(B, 1, H, dh).transpose(1, 2)

            if cache.self_k[idx] is None:
                k_all = k_new
                v_all = v_new
            else:
                k_all = torch.cat([cache.self_k[idx], k_new], dim=2)
                v_all = torch.cat([cache.self_v[idx], v_new], dim=2)
            cache.self_k[idx] = k_all
            cache.self_v[idx] = v_all

            sa_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
            sa_out = sa_out.transpose(1, 2).contiguous().view(B, 1, d)
            x = x + layer.self_attn.out_proj(sa_out)

            # 2. Pre-LN Cross-Attention against cached Content Prefix K/V
            x_n2 = layer.norm2(x)
            w_cq, _, _, b_cq, _, _ = _split_in_proj(layer.multihead_attn)
            cq = F.linear(x_n2, w_cq, b_cq).view(B, 1, H, dh).transpose(1, 2)
            ca_out = F.scaled_dot_product_attention(
                cq, cache.cross_k[idx], cache.cross_v[idx], is_causal=False
            )
            ca_out = ca_out.transpose(1, 2).contiguous().view(B, 1, d)
            x = x + layer.multihead_attn.out_proj(ca_out)

            # 3. Pre-LN Feed-Forward Block
            x_n3 = layer.norm3(x)
            ff = layer.linear2(layer.activation(layer.linear1(x_n3)))
            x = x + ff

        hidden = self.dec_norm(x).squeeze(1)  # [B, d]
        pred_vec = F.normalize(self.next_user_head(hidden), dim=-1)  # [B, user_emb_dim]
        cache.step = t + 1
        return pred_vec, hidden, cache

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        memory = self.encode_prefix(batch)
        pos_user_seq = batch["pos_user_seq"]
        B, L = pos_user_seq.shape
        device = pos_user_seq.device

        dec_in = self.build_decoder_inputs(
            pos_user_seq,
            engagement_tier=batch.get("engagement_tier"),
        )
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

        if self.value_head is not None:
            result["value_logits"] = self.value_head(hidden).squeeze(-1)

        if "exposed_neg_seq" in batch:
            cand_uids = torch.cat(
                [pos_user_seq.unsqueeze(-1), batch["exposed_neg_seq"]], dim=-1
            )
            cand_vecs = self.user_tower.get_target_vectors(
                cand_uids, stop_grad=self.model_cfg.stop_grad
            )
            result["exposure_logits"] = self.score_exposure(hidden, pred_vecs, cand_vecs)

        return result
