"""Content Prefix Embedding & Sequential UID / User Representation Tower."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nur.config import DataConfig, ModelConfig


class ContentPrefixEncoder(nn.Module):
    """Encodes cold-start item attributes into a sequence of K prefix tokens.

    Prefix slots (K = 6):
      0: Category embedding
      1: Subcategory embedding
      2: Pooled multi-hot tag embedding
      3: Creator tier embedding
      4: Duration bucket embedding
      5: Multimodal dense content embedding
    """

    NUM_PREFIX_TOKENS = 6

    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig) -> None:
        super().__init__()
        d = model_cfg.d_model
        self.use_prefix = model_cfg.use_prefix

        self.cat_emb = nn.Embedding(data_cfg.num_categories, d)
        self.subcat_emb = nn.Embedding(data_cfg.num_subcategories, d)
        self.tag_emb = nn.Embedding(data_cfg.num_tags, d)
        self.creator_emb = nn.Embedding(data_cfg.num_creator_tiers, d)
        self.duration_emb = nn.Embedding(data_cfg.num_duration_buckets, d)
        self.dense_proj = nn.Sequential(
            nn.Linear(data_cfg.content_dense_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Learned mask token used when `use_prefix=False` (no_prefix ablation)
        self.mask_prefix_tokens = nn.Parameter(
            torch.randn(1, self.NUM_PREFIX_TOKENS, d) * 0.02
        )
        self.slot_pos_emb = nn.Parameter(
            torch.randn(1, self.NUM_PREFIX_TOKENS, d) * 0.02
        )
        self.norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(model_cfg.dropout)

    def forward(
        self,
        category_id: torch.Tensor,
        subcategory_id: torch.Tensor,
        tag_ids: torch.Tensor,
        creator_tier: torch.Tensor,
        duration_bucket: torch.Tensor,
        content_dense: torch.Tensor,
    ) -> torch.Tensor:
        """Returns prefix token tensor of shape [B, NUM_PREFIX_TOKENS, d_model]."""
        B = category_id.size(0)
        if not self.use_prefix:
            tokens = self.mask_prefix_tokens.expand(B, -1, -1)
            return self.dropout(self.norm(tokens + self.slot_pos_emb))

        cat_tok = self.cat_emb(category_id)
        sub_tok = self.subcat_emb(subcategory_id)
        tag_tok = self.tag_emb(tag_ids).mean(dim=1)
        creator_tok = self.creator_emb(creator_tier)
        dur_tok = self.duration_emb(duration_bucket)
        dense_tok = self.dense_proj(content_dense)

        tokens = torch.stack(
            [cat_tok, sub_tok, tag_tok, creator_tok, dur_tok, dense_tok], dim=1
        )
        return self.dropout(self.norm(tokens + self.slot_pos_emb))


class UserRepresentationTower(nn.Module):
    """Decoupled User Representation Tower for Target User Keys & Sequential UID Inputs.

    Design rationale (Douyin NUR / BYOL Stop-Gradient):
      - Target user retrieval keys `e_u` project static upstream user-tower features `x_u`
        through an orthogonally-initialized target projection + learnable residual MLP/UID table.
      - Sequential UID decoder inputs consume `e_u.detach()` concatenated with a separate
        regularized sequential UID embedding, ensuring Decoder sequence optimization never
        corrupts the target retrieval index.
      - When `stop_grad=True`, target user keys are detached in InfoNCE, Exposure BCE, and
        Position-wise UID Regression, preserving full spectral Effective Rank.
      - When `stop_grad=False`, symmetric UID regression gradients flow directly into the
        target user projection, inducing measurable representation collapse.
    """

    def __init__(
        self,
        num_users: int,
        user_feat_dim: int,
        user_emb_dim: int,
        d_model: int,
        dropout: float = 0.1,
        user_features: Optional[torch.Tensor] = None,
        use_seq_uid_table: bool = True,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.user_feat_dim = user_feat_dim
        self.user_emb_dim = user_emb_dim
        self.use_seq_uid_table = use_seq_uid_table

        if user_features is None:
            feat_buf = F.normalize(torch.randn(num_users, user_feat_dim), dim=-1)
        else:
            feat_buf = user_features.detach().float().clone()
        self.register_buffer("user_features", feat_buf, persistent=False)

        # Target user key projection (orthogonal init preserves full upstream rank)
        self.feat_proj = nn.Linear(user_feat_dim, user_emb_dim, bias=False)
        nn.init.orthogonal_(self.feat_proj.weight)

        self.target_adapter = nn.Sequential(
            nn.Linear(user_feat_dim, user_emb_dim),
            nn.GELU(),
            nn.Linear(user_emb_dim, user_emb_dim),
        )
        nn.init.zeros_(self.target_adapter[-1].weight)
        nn.init.zeros_(self.target_adapter[-1].bias)

        self.target_uid_emb = nn.Embedding(num_users, user_emb_dim)
        nn.init.normal_(self.target_uid_emb.weight, mean=0.0, std=0.02)

        # Separate compact Sequential UID residual embedding for Transformer Decoder inputs
        seq_id_dim = min(32, user_emb_dim)
        self.seq_uid_emb = nn.Embedding(num_users, seq_id_dim)
        nn.init.normal_(self.seq_uid_emb.weight, mean=0.0, std=0.02)
        self.seq_uid_drop = nn.Dropout(dropout)

        self.seq_input_proj = nn.Sequential(
            nn.Linear(user_emb_dim + user_feat_dim + seq_id_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def get_target_vectors(
        self,
        user_ids: torch.Tensor,
        stop_grad: bool = False,
    ) -> torch.Tensor:
        """Compute L2-normalized target user vectors [..., user_emb_dim]."""
        feats = self.user_features[user_ids].to(self.feat_proj.weight.dtype)
        base = self.feat_proj(feats) + self.target_adapter(feats) + self.target_uid_emb(user_ids)
        vec = F.normalize(base, dim=-1)
        if stop_grad:
            return vec.detach()
        return vec

    @torch.no_grad()
    def get_all_target_vectors(self, chunk_size: int = 65536) -> torch.Tensor:
        """Compute full user catalog target embeddings [num_users, user_emb_dim]."""
        device = self.feat_proj.weight.device
        out = []
        for start in range(0, self.num_users, chunk_size):
            end = min(self.num_users, start + chunk_size)
            uids = torch.arange(start, end, device=device, dtype=torch.long)
            out.append(self.get_target_vectors(uids, stop_grad=True).float())
        return torch.cat(out, dim=0)

    def get_sequential_embeddings(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Compute Sequential UID embeddings [..., d_model] fed into Transformer Decoder."""
        feats = self.user_features[user_ids].to(self.feat_proj.weight.dtype)
        tgt_detached = self.get_target_vectors(user_ids, stop_grad=True)
        if self.use_seq_uid_table:
            uid_res = self.seq_uid_drop(self.seq_uid_emb(user_ids))
        else:
            uid_res = torch.zeros((*user_ids.shape, self.seq_uid_emb.embedding_dim), device=feats.device, dtype=feats.dtype)
        combined = torch.cat([tgt_detached, feats, uid_res], dim=-1)
        return self.seq_input_proj(combined)
