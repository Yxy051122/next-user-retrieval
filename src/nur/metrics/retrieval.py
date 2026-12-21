"""Exact Full-Catalog Next-User Retrieval & Representation Health Evaluation.

Computes:
  - Overall Recall@{K}, NDCG@{K}, and MRR across the entire user catalog
    (with historical positive users u_0..u_{t-1} masked out at step t).
  - Bucketed cold-start analysis:
      * zero_interaction (t == 0)
      * existing_interaction (t >= 1)
      * early_warmup (1 <= t <= 3)
      * warm_diffusion (t >= 4)
      * step_trajectory (exact metrics at every step t = 0 .. L-1)
  - Optional Engagement-Value metrics (when `engagement_weight` / `high_value_label` exist):
      * high_value_users (deep watch / completion / like / follow subset)
      * value_weighted_ndcg@K & value_weighted_recall@K
  - Representation collapse diagnostics (Effective Rank, Uniformity, Alignment).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def _effective_rank(x: torch.Tensor, max_rows: int = 4096) -> float:
    """Spectral entropy effective rank: exp(-sum(p_i log p_i)) of singular values."""
    if x.size(0) > max_rows:
        idx = torch.linspace(0, x.size(0) - 1, max_rows, device=x.device).long()
        x = x[idx]
    x_centered = x.float() - x.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x_centered)
    s = s.clamp_min(1e-12)
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum().item()
    return float(math.exp(entropy))


@torch.no_grad()
def _uniformity(x: torch.Tensor, max_rows: int = 2048) -> float:
    """Wang & Isola (2020) hyperspherical uniformity: log E[exp(-2 ||u - v||^2)]."""
    if x.size(0) > max_rows:
        idx = torch.linspace(0, x.size(0) - 1, max_rows, device=x.device).long()
        x = x[idx]
    x = x.float()
    sq_dists = torch.pdist(x, p=2).pow(2)
    return float(sq_dists.mul(-2.0).exp().mean().clamp_min(1e-12).log().item())


def _summarize_ranks(
    ranks: torch.Tensor,
    topk_list: List[int],
    weights: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Summarize 1-indexed target ranks into Recall@K, NDCG@K, MRR (+ optional value-weighted)."""
    if ranks.numel() == 0:
        return {}
    ranks_f = ranks.float()
    metrics: Dict[str, float] = {
        "count": int(ranks.numel()),
        "mrr": float((1.0 / ranks_f).mean().item()),
        "mean_rank": float(ranks_f.mean().item()),
    }
    w_norm = None
    if weights is not None and weights.numel() == ranks.numel():
        w = weights.float()
        w_sum = w.sum().clamp_min(1e-6)
        w_norm = w / w_sum
        metrics["value_weighted_mrr"] = float(((1.0 / ranks_f) * w_norm).sum().item())

    for k in topk_list:
        hit = (ranks <= k).float()
        metrics[f"recall@{k}"] = float(hit.mean().item())
        ndcg = torch.where(
            ranks <= k,
            1.0 / torch.log2(ranks_f + 1.0),
            torch.zeros_like(ranks_f),
        )
        metrics[f"ndcg@{k}"] = float(ndcg.mean().item())
        if w_norm is not None:
            metrics[f"value_weighted_recall@{k}"] = float((hit * w_norm).sum().item())
            metrics[f"value_weighted_ndcg@{k}"] = float((ndcg * w_norm).sum().item())
    return metrics


def summarize_rank_matrix(
    ranks_mat: torch.Tensor,
    topk_list: List[int],
    weights_mat: Optional[torch.Tensor] = None,
    high_value_mat: Optional[torch.Tensor] = None,
    rep_health: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Aggregate a [N_items, L] matrix of 1-indexed target ranks into standard report dict."""
    N_items, L = ranks_mat.shape
    w_flat = weights_mat.reshape(-1) if weights_mat is not None else None
    overall = _summarize_ranks(ranks_mat.reshape(-1), topk_list, weights=w_flat)

    w_z0 = weights_mat[:, 0].reshape(-1) if weights_mat is not None else None
    zero_inter = _summarize_ranks(ranks_mat[:, 0].reshape(-1), topk_list, weights=w_z0)

    existing_inter = (
        _summarize_ranks(
            ranks_mat[:, 1:].reshape(-1),
            topk_list,
            weights=weights_mat[:, 1:].reshape(-1) if weights_mat is not None else None,
        )
        if L > 1
        else {}
    )
    early_end = min(L, 4)
    early_warmup = (
        _summarize_ranks(
            ranks_mat[:, 1:early_end].reshape(-1),
            topk_list,
            weights=weights_mat[:, 1:early_end].reshape(-1) if weights_mat is not None else None,
        )
        if L > 1
        else {}
    )
    warm_diffusion = (
        _summarize_ranks(
            ranks_mat[:, 4:].reshape(-1),
            topk_list,
            weights=weights_mat[:, 4:].reshape(-1) if weights_mat is not None else None,
        )
        if L > 4
        else {}
    )

    buckets: Dict[str, Any] = {
        "zero_interaction": zero_inter,
        "existing_interaction": existing_inter,
        "early_warmup": early_warmup,
        "warm_diffusion": warm_diffusion,
    }

    if high_value_mat is not None:
        hv_mask = high_value_mat.bool().reshape(-1)
        lv_mask = ~hv_mask
        if hv_mask.any():
            buckets["high_value_users"] = _summarize_ranks(
                ranks_mat.reshape(-1)[hv_mask], topk_list
            )
        if lv_mask.any():
            buckets["shallow_click_users"] = _summarize_ranks(
                ranks_mat.reshape(-1)[lv_mask], topk_list
            )

    step_trajectory = [
        {
            "step": t,
            **_summarize_ranks(
                ranks_mat[:, t],
                topk_list,
                weights=weights_mat[:, t] if weights_mat is not None else None,
            ),
        }
        for t in range(L)
    ]

    return {
        "num_items": int(N_items),
        "seq_len": int(L),
        "overall": overall,
        "buckets": buckets,
        "step_trajectory": step_trajectory,
        "representation_health": rep_health or {},
    }


@torch.no_grad()
def evaluate_retrieval(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    topk_list: List[int] | None = None,
    bf16: bool = True,
) -> Dict[str, Any]:
    """Run exact full-catalog retrieval evaluation across all items & sequence steps."""
    if topk_list is None:
        topk_list = [1, 5, 10, 20]

    raw_model = model.module if hasattr(model, "module") else model
    raw_model.eval()

    user_catalog = raw_model.user_tower.get_all_target_vectors().to(device)  # [U, D]
    user_catalog_t = user_catalog.t().contiguous()                           # [D, U]

    all_ranks: List[torch.Tensor] = []
    all_weights: List[torch.Tensor] = []
    all_hv: List[torch.Tensor] = []
    pred_samples: List[torch.Tensor] = []
    align_sq_sum = 0.0
    align_count = 0

    for batch in loader:
        batch_dev = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(bf16 and device.type == "cuda"),
        ):
            out = raw_model(batch_dev)

        pred_vecs = out["pred_vecs"].float()  # [B, L, D]
        pos_uids = batch_dev["pos_user_seq"]  # [B, L]
        B, L, D = pred_vecs.shape

        tgt_vecs = user_catalog[pos_uids]
        align_sq_sum += float((pred_vecs - tgt_vecs).pow(2).sum(dim=-1).sum().item())
        align_count += B * L
        if len(pred_samples) < 8:
            pred_samples.append(pred_vecs.reshape(-1, D)[:512].cpu())

        # Exact full-catalog cosine scores [B, L, U]
        scores = torch.matmul(pred_vecs, user_catalog_t)

        # Mask out previously interacted users u_0..u_{t-1} at each step t >= 1
        batch_idx = torch.arange(B, device=device)
        for t in range(1, L):
            prev_uids = pos_uids[:, :t]
            scores[batch_idx.unsqueeze(1), t, prev_uids] = -1e9

        target_scores = scores.gather(2, pos_uids.unsqueeze(-1))
        ranks = (scores > target_scores).sum(dim=-1) + 1
        all_ranks.append(ranks.cpu())

        if "engagement_weight" in batch:
            all_weights.append(batch["engagement_weight"].cpu())
        if "high_value_label" in batch:
            all_hv.append(batch["high_value_label"].cpu())

    ranks_mat = torch.cat(all_ranks, dim=0)
    weights_mat = torch.cat(all_weights, dim=0) if all_weights else None
    hv_mat = torch.cat(all_hv, dim=0) if all_hv else None

    pred_cat = torch.cat(pred_samples, dim=0).to(device)
    rep_health = {
        "user_effective_rank": _effective_rank(user_catalog),
        "pred_effective_rank": _effective_rank(pred_cat),
        "user_uniformity": _uniformity(user_catalog),
        "alignment_l2_sq": align_sq_sum / max(1, align_count),
    }

    return summarize_rank_matrix(
        ranks_mat=ranks_mat,
        topk_list=topk_list,
        weights_mat=weights_mat,
        high_value_mat=hv_mat,
        rep_health=rep_health,
    )
