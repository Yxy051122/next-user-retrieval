"""Synthetic Content Cold-Start & Dynamic Audience Diffusion Simulator.

Models the core physics of short-video cold-start recommendation (e.g., Douyin Next-User Retrieval):
  1. Existing users have warm latent interest vectors & static upstream user-tower features.
  2. Cold-start items arrive with strictly unseen IDs (disjoint train/val/test item splits)
     and observable Content Prefix attributes (category, subcategory, tags, creator tier,
     duration bucket, and noisy multimodal dense features).
  3. Each item's target audience evolves dynamically from t=0 (Zero-Interaction pure cold start,
     governed primarily by Content Prefix) through t=1..3 (Early Warm-Up, revealing hidden
     item nuance) to t>=4 (Warm Diffusion / audience circle expansion).
  4. Exposed non-interacting negatives combine semi-hard coarse-retrieval impressions with
     random negatives to train the Exposure-Interaction BCE head.
  5. Records exact Bayes-Optimal Oracle Recall@5 (using ground-truth a_{i,t} and z_u)
     as a theoretical ceiling reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from nur.config import DataConfig


@dataclass
class SplitTensors:
    item_ids: torch.Tensor          # [N]
    category_id: torch.Tensor       # [N]
    subcategory_id: torch.Tensor    # [N]
    tag_ids: torch.Tensor           # [N, T]
    creator_tier: torch.Tensor      # [N]
    duration_bucket: torch.Tensor   # [N]
    content_dense: torch.Tensor     # [N, D_dense]
    pos_user_seq: torch.Tensor      # [N, L]
    exposed_neg_seq: torch.Tensor   # [N, L, M_neg]


@dataclass
class SyntheticWorld:
    cfg: DataConfig
    user_features: torch.Tensor     # [num_users, user_feat_dim]
    user_latent: torch.Tensor       # [num_users, latent_dim]
    user_category: torch.Tensor     # [num_users]
    train: SplitTensors
    val: SplitTensors
    test: SplitTensors
    oracle_test_metrics: Dict[str, Any] = field(default_factory=dict)


def _normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


@torch.no_grad()
def _generate_items_split(
    num_items: int,
    item_id_offset: int,
    cfg: DataConfig,
    cat_vecs: torch.Tensor,
    subcat_vecs: torch.Tensor,
    tag_vecs: torch.Tensor,
    creator_vecs: torch.Tensor,
    dur_vecs: torch.Tensor,
    dense_proj: torch.Tensor,
    user_latent: torch.Tensor,
    gen: torch.Generator,
    device: torch.device,
    record_oracle: bool = False,
) -> Tuple[SplitTensors, Dict[str, Any]]:
    D = cfg.latent_dim
    L = cfg.seq_len
    U = cfg.num_users
    M = cfg.num_exposed_negatives

    item_ids = torch.arange(item_id_offset, item_id_offset + num_items, dtype=torch.long)
    category_id = torch.randint(0, cfg.num_categories, (num_items,), generator=gen)
    sub_per_cat = max(1, cfg.num_subcategories // cfg.num_categories)
    sub_offset = torch.randint(0, sub_per_cat, (num_items,), generator=gen)
    subcategory_id = (category_id * sub_per_cat + sub_offset) % cfg.num_subcategories

    tag_per_cat = max(1, cfg.num_tags // cfg.num_categories)
    local_tags = (
        category_id.unsqueeze(1) * tag_per_cat
        + torch.randint(0, tag_per_cat, (num_items, cfg.tags_per_item), generator=gen)
    ) % cfg.num_tags
    cross_tag = torch.randint(0, cfg.num_tags, (num_items, 1), generator=gen)
    tag_ids = torch.cat([local_tags[:, :-1], cross_tag], dim=1)

    creator_tier = torch.randint(0, cfg.num_creator_tiers, (num_items,), generator=gen)
    duration_bucket = torch.randint(0, cfg.num_duration_buckets, (num_items,), generator=gen)

    # Observable prefix latent representation
    prefix_vec = _normalize(
        0.48 * cat_vecs[category_id]
        + 0.34 * subcat_vecs[subcategory_id]
        + 0.24 * tag_vecs[tag_ids].mean(dim=1)
        + 0.14 * creator_vecs[creator_tier]
        + 0.10 * dur_vecs[duration_bucket]
    )

    # Hidden item nuance (unobserved in metadata; revealed by actual early user engagement)
    nuance_vec = _normalize(torch.randn((num_items, D), generator=gen))

    # Audience diffusion drift target (adjacent category + creator style expansion)
    drift_cat = (category_id + torch.randint(1, 5, (num_items,), generator=gen)) % cfg.num_categories
    drift_vec = _normalize(
        0.55 * cat_vecs[drift_cat]
        + 0.25 * tag_vecs[cross_tag.squeeze(1)]
        + 0.45 * nuance_vec
    )

    # Observable noisy multimodal dense content embedding
    clean_dense = (prefix_vec + 0.12 * nuance_vec) @ dense_proj
    content_dense = _normalize(
        clean_dense + cfg.content_noise_std * torch.randn(clean_dense.shape, generator=gen)
    )

    user_latent_dev = user_latent.to(device)
    prefix_dev = prefix_vec.to(device)
    nuance_dev = nuance_vec.to(device)
    drift_dev = drift_vec.to(device)

    pos_user_seq = torch.empty((num_items, L), dtype=torch.long)
    exposed_neg_seq = torch.empty((num_items, L, M), dtype=torch.long)
    oracle_ranks = torch.empty((num_items, L), dtype=torch.long) if record_oracle else None

    dev_gen = torch.Generator(device=device)
    dev_gen.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item()))

    chunk_size = 1024
    num_hard = int(round(M * cfg.hard_neg_ratio))
    num_rand = M - num_hard

    for start in range(0, num_items, chunk_size):
        end = min(num_items, start + chunk_size)
        B = end - start
        p_b = prefix_dev[start:end]
        n_b = nuance_dev[start:end]
        d_b = drift_dev[start:end]

        used_mask = torch.zeros((B, U), dtype=torch.bool, device=device)
        running_user_sum = torch.zeros((B, D), device=device)

        pos_chunk = torch.empty((B, L), dtype=torch.long, device=device)
        neg_chunk = torch.empty((B, L, M), dtype=torch.long, device=device)
        rank_chunk = torch.empty((B, L), dtype=torch.long, device=device) if record_oracle else None

        for t in range(L):
            if t == 0:
                # Pure Cold Start (Zero-Interaction): dominated by observable Content Prefix
                aud_t = _normalize(cfg.prefix_signal_weight * p_b + 0.16 * n_b)
            else:
                alpha_t = cfg.drift_strength * (t / max(1, L - 1))
                beta_t = cfg.nuance_weight * min(1.0, t / 2.0)
                hist_mean = _normalize(running_user_sum / float(t))
                aud_t = _normalize(
                    (1.0 - alpha_t) * p_b
                    + alpha_t * d_b
                    + beta_t * n_b
                    + cfg.momentum_feedback_weight * hist_mean
                )

            logits = (aud_t @ user_latent_dev.t()) / cfg.sampling_temp
            logits_masked = logits.masked_fill(used_mask, -1e9)

            probs = F.softmax(logits_masked, dim=-1)
            u_t = torch.multinomial(probs, num_samples=1, generator=dev_gen).squeeze(-1)
            pos_chunk[:, t] = u_t

            if record_oracle and rank_chunk is not None:
                tgt_s = logits_masked.gather(1, u_t.unsqueeze(1))
                rank_chunk[:, t] = (logits_masked > tgt_s).sum(dim=-1) + 1

            used_mask.scatter_(1, u_t.unsqueeze(1), True)
            running_user_sum = running_user_sum + user_latent_dev[u_t]

            # Semi-hard exposed negatives (rank 3..56) + random negatives
            neg_parts = []
            if num_hard > 0:
                cand_k = min(U - 1, 56)
                _, top_idx = torch.topk(logits.masked_fill(used_mask, -1e9), k=cand_k, dim=-1)
                pool_start = min(3, cand_k - num_hard - 1)
                hard_pool = top_idx[:, pool_start:]
                rand_cols = torch.randint(
                    0, hard_pool.size(1), (B, num_hard), generator=dev_gen, device=device
                )
                neg_parts.append(torch.gather(hard_pool, 1, rand_cols))
            if num_rand > 0:
                rand_negs = torch.randint(0, U, (B, num_rand), generator=dev_gen, device=device)
                collide = rand_negs == u_t.unsqueeze(1)
                if collide.any():
                    rand_negs = torch.where(collide, (rand_negs + 1) % U, rand_negs)
                neg_parts.append(rand_negs)
            neg_chunk[:, t, :] = torch.cat(neg_parts, dim=-1)

        pos_user_seq[start:end] = pos_chunk.cpu()
        exposed_neg_seq[start:end] = neg_chunk.cpu()
        if record_oracle and oracle_ranks is not None and rank_chunk is not None:
            oracle_ranks[start:end] = rank_chunk.cpu()

    oracle_summary: Dict[str, Any] = {}
    if record_oracle and oracle_ranks is not None:
        r_all = oracle_ranks.reshape(-1)
        r_zero = oracle_ranks[:, 0]
        r_exist = oracle_ranks[:, 1:].reshape(-1)
        oracle_summary = {
            "overall_recall@5": float((r_all <= 5).float().mean().item()),
            "overall_recall@10": float((r_all <= 10).float().mean().item()),
            "zero_interaction_recall@5": float((r_zero <= 5).float().mean().item()),
            "existing_interaction_recall@5": float((r_exist <= 5).float().mean().item()),
        }

    return (
        SplitTensors(
            item_ids=item_ids,
            category_id=category_id,
            subcategory_id=subcategory_id,
            tag_ids=tag_ids,
            creator_tier=creator_tier,
            duration_bucket=duration_bucket,
            content_dense=content_dense,
            pos_user_seq=pos_user_seq,
            exposed_neg_seq=exposed_neg_seq,
        ),
        oracle_summary,
    )


@torch.no_grad()
def build_synthetic_world(
    cfg: DataConfig,
    device: str | torch.device = "cpu",
) -> SyntheticWorld:
    """Build deterministic cold-start synthetic world with disjoint train/val/test items."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(cfg.data_seed)
    D = cfg.latent_dim

    cat_vecs = _normalize(torch.randn((cfg.num_categories, D), generator=gen))
    sub_per_cat = max(1, cfg.num_subcategories // cfg.num_categories)
    sub_parent = (torch.arange(cfg.num_subcategories) // sub_per_cat).clamp(
        max=cfg.num_categories - 1
    )
    subcat_vecs = _normalize(
        0.65 * cat_vecs[sub_parent]
        + 0.75 * _normalize(torch.randn((cfg.num_subcategories, D), generator=gen))
    )
    tag_vecs = _normalize(torch.randn((cfg.num_tags, D), generator=gen))
    creator_vecs = _normalize(torch.randn((cfg.num_creator_tiers, D), generator=gen))
    dur_vecs = _normalize(torch.randn((cfg.num_duration_buckets, D), generator=gen))

    U = cfg.num_users
    user_cat = torch.randint(0, cfg.num_categories, (U,), generator=gen)
    user_sub = (
        user_cat * sub_per_cat + torch.randint(0, sub_per_cat, (U,), generator=gen)
    ) % cfg.num_subcategories
    user_idio = _normalize(torch.randn((U, D), generator=gen))
    user_latent = _normalize(
        0.48 * cat_vecs[user_cat] + 0.36 * subcat_vecs[user_sub] + 0.48 * user_idio
    )

    q_mat, _ = torch.linalg.qr(torch.randn((D, max(D, cfg.user_feat_dim)), generator=gen))
    user_obs_proj = q_mat[:, : cfg.user_feat_dim]
    user_features = _normalize(
        user_latent @ user_obs_proj
        + cfg.user_feat_noise_std * torch.randn((U, cfg.user_feat_dim), generator=gen)
    )

    dense_q, _ = torch.linalg.qr(torch.randn((D, max(D, cfg.content_dense_dim)), generator=gen))
    dense_proj = dense_q[:, : cfg.content_dense_dim]

    train_split, _ = _generate_items_split(
        cfg.num_train_items, 0, cfg, cat_vecs, subcat_vecs, tag_vecs, creator_vecs,
        dur_vecs, dense_proj, user_latent, gen, dev, record_oracle=False,
    )
    val_split, _ = _generate_items_split(
        cfg.num_val_items, cfg.num_train_items, cfg, cat_vecs, subcat_vecs, tag_vecs,
        creator_vecs, dur_vecs, dense_proj, user_latent, gen, dev, record_oracle=False,
    )
    test_split, oracle_test = _generate_items_split(
        cfg.num_test_items, cfg.num_train_items + cfg.num_val_items, cfg, cat_vecs,
        subcat_vecs, tag_vecs, creator_vecs, dur_vecs, dense_proj, user_latent, gen, dev,
        record_oracle=True,
    )

    return SyntheticWorld(
        cfg=cfg,
        user_features=user_features,
        user_latent=user_latent,
        user_category=user_cat,
        train=train_split,
        val=val_split,
        test=test_split,
        oracle_test_metrics=oracle_test,
    )


class NURDataset(Dataset):
    """Map-style dataset wrapping a SplitTensors cold-start split."""

    def __init__(self, split: SplitTensors) -> None:
        self.split = split

    def __len__(self) -> int:
        return int(self.split.item_ids.size(0))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.split
        return {
            "item_id": s.item_ids[idx],
            "category_id": s.category_id[idx],
            "subcategory_id": s.subcategory_id[idx],
            "tag_ids": s.tag_ids[idx],
            "creator_tier": s.creator_tier[idx],
            "duration_bucket": s.duration_bucket[idx],
            "content_dense": s.content_dense[idx],
            "pos_user_seq": s.pos_user_seq[idx],
            "exposed_neg_seq": s.exposed_neg_seq[idx],
        }


class LargeScaleSyntheticNURDataset(Dataset):
    """Memory-efficient million-user synthetic dataset for multi-GPU DDP scaling benchmarks."""

    def __init__(
        self,
        num_items: int,
        num_users: int,
        seq_len: int,
        cfg: DataConfig,
        seed: int = 1234,
    ) -> None:
        self.num_items = num_items
        self.num_users = num_users
        self.seq_len = seq_len
        self.cfg = cfg
        self.seed = seed

        g = torch.Generator().manual_seed(seed)
        self.category_id = torch.randint(0, cfg.num_categories, (num_items,), generator=g)
        self.subcategory_id = torch.randint(0, cfg.num_subcategories, (num_items,), generator=g)
        self.tag_ids = torch.randint(0, cfg.num_tags, (num_items, cfg.tags_per_item), generator=g)
        self.creator_tier = torch.randint(0, cfg.num_creator_tiers, (num_items,), generator=g)
        self.duration_bucket = torch.randint(0, cfg.num_duration_buckets, (num_items,), generator=g)
        self.content_dense = _normalize(
            torch.randn((num_items, cfg.content_dense_dim), generator=g)
        )
        cluster_size = max(1, num_users // cfg.num_categories)
        base = self.category_id.unsqueeze(1) * cluster_size
        offsets = torch.randint(0, cluster_size, (num_items, seq_len), generator=g)
        self.pos_user_seq = (base + offsets) % num_users
        self.exposed_neg_seq = torch.randint(
            0, num_users, (num_items, seq_len, cfg.num_exposed_negatives), generator=g
        )

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "item_id": torch.tensor(idx, dtype=torch.long),
            "category_id": self.category_id[idx],
            "subcategory_id": self.subcategory_id[idx],
            "tag_ids": self.tag_ids[idx],
            "creator_tier": self.creator_tier[idx],
            "duration_bucket": self.duration_bucket[idx],
            "content_dense": self.content_dense[idx],
            "pos_user_seq": self.pos_user_seq[idx],
            "exposed_neg_seq": self.exposed_neg_seq[idx],
        }
