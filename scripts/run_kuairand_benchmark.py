#!/usr/bin/env python3
"""Track C + Track D: Real Short-Video Cold-Start Benchmark on KuaiRand-Pure.

Evaluates 8 methods on 27,285 real Kuaishou users and strictly unseen chronological
cold-start test videos (with real exposed non-clicked impressions & watch-time tiers):
  1. popularity           : Global train positive frequency ranking
  2. itemcf_cooccur       : Sparse User-User Cosine Co-occurrence (train videos only)
  3. content_only         : Static Content-Prefix Tower (zero sequence history)
  4. two_tower_meanpool   : Content Tower + Causal Mean-Pool Warmup (non-autoregressive)
  5. nur_no_prefix        : NUR Causal UID Decoder without Content Prefix
  6. nur_no_exposed_bce   : NUR without Real Exposed Non-Clicked Negatives
  7. nur_full             : Full NUR (Content-Prefix + Causal UID + InfoNCE + Real BCE + Stop-Grad)
  8. nur_value_iaa        : Short-Drama / IAA Value-Weighted Multi-Objective NUR
                            (Engagement-Tier conditioning + Value-Weighted Loss + Value Head)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nur.config import DataConfig, LossConfig, ModelConfig, RunConfig, TrainConfig
from nur.data.kuairand import KuaiRandColdStartDataset, build_kuairand_coldstart_bundle
from nur.losses.joint_loss import NURJointLoss
from nur.metrics.retrieval import evaluate_retrieval, summarize_rank_matrix
from nur.models.baselines import TwoTowerMeanPoolModel
from nur.models.nur_transformer import NURTransformer


TOPK_REAL = [10, 20, 50, 100]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_popularity_baseline(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Rank all 27,285 users by train positive frequency (masking prior users at t>=1)."""
    pop = bundle["user_train_pop"].float()  # [U]
    test = bundle["test"]
    pos_seq = test["pos_user_seq"]  # [N, L]
    N, L = pos_seq.shape

    ranks_mat = torch.zeros((N, L), dtype=torch.long)
    # Pre-sort scores once; tie-break deterministically by index
    pop_scores = pop + torch.arange(pop.numel(), dtype=torch.float32) * 1e-7
    for i in range(N):
        seen = set()
        for t in range(L):
            u_t = int(pos_seq[i, t].item())
            target_s = pop_scores[u_t]
            higher = int((pop_scores > target_s).sum().item())
            # Subtract seen users that scored strictly higher than target
            seen_higher = sum(1 for su in seen if pop_scores[su] > target_s)
            ranks_mat[i, t] = higher - seen_higher + 1
            seen.add(u_t)

    return summarize_rank_matrix(
        ranks_mat=ranks_mat,
        topk_list=TOPK_REAL,
        weights_mat=test["engagement_weight"],
        high_value_mat=test["high_value_label"],
    )


@torch.no_grad()
def evaluate_itemcf_baseline(bundle: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Sparse User-User Cosine Co-occurrence Collaborative Filtering (train videos only).

    At t=0 (zero interactions): falls back to popularity prior.
    At t>=1: scores candidate user v by sum_{u in hist} cos(u, v) + small popularity tie-break.
    Computed exactly on GPU via sparse-dense / normalized matrix product over all 27,285 users!
    """
    num_users = int(bundle["data_cfg"].num_users)
    train_lists: List[List[int]] = bundle["train_pos_lists"]
    n_train_v = len(train_lists)

    # Build sparse normalized (User x TrainVideo) matrix A with IDF column weights
    rows: List[int] = []
    cols: List[int] = []
    for v_idx, ulist in enumerate(train_lists):
        for u in ulist:
            rows.append(u)
            cols.append(v_idx)

    rows_t = torch.tensor(rows, dtype=torch.long)
    cols_t = torch.tensor(cols, dtype=torch.long)
    col_deg = torch.bincount(cols_t, minlength=n_train_v).float()
    vals_t = 1.0 / torch.sqrt(col_deg[cols_t] + 5.0)

    # Row-normalize so A[u] has unit L2 norm -> (A @ A^T)[u, v] = exact cosine similarity!
    row_sq = torch.zeros(num_users, dtype=torch.float32)
    row_sq.scatter_add_(0, rows_t, vals_t * vals_t)
    row_norm = row_sq.sqrt().clamp_min(1e-6)
    vals_norm = vals_t / row_norm[rows_t]

    A = torch.sparse_coo_tensor(
        torch.stack([rows_t, cols_t], dim=0),
        vals_norm,
        size=(num_users, n_train_v),
        device=device,
    ).coalesce()
    At = A.transpose(0, 1).coalesce()

    pop = bundle["user_train_pop"].float().to(device)
    pop_prior = (pop / pop.max().clamp_min(1.0)) * 1e-3

    test = bundle["test"]
    pos_seq = test["pos_user_seq"].to(device)  # [N, L]
    N, L = pos_seq.shape
    ranks_mat = torch.zeros((N, L), dtype=torch.long)

    # Evaluate in mini-batches of items on GPU
    # For a batch of B items at step t: query vector q_v = sum_{k<t} A[u_k] [B, V], scores = q_v @ A^T = (A @ q_v^T)^T [B, U]
    # Note: convert A_dense_t = A.to_dense() [U, V] (~27k x 5.5k x 2 bytes FP16 = 300 MB -> instant on H100!)
    A_fp16 = A.to_dense().half()  # [U, V]
    At_fp16 = A_fp16.t().contiguous()  # [V, U]
    bs = 128
    for start in range(0, N, bs):
        end = min(N, start + bs)
        b_pos = pos_seq[start:end]  # [B, L]
        B = b_pos.size(0)
        b_idx = torch.arange(B, device=device)

        # t = 0: pure popularity fallback
        s0 = pop_prior.unsqueeze(0).expand(B, -1)
        tgt0 = s0.gather(1, b_pos[:, 0:1])
        ranks_mat[start:end, 0] = ((s0 > tgt0).sum(dim=-1) + 1).cpu()

        # t >= 1: accumulate historical user profiles in [B, V]
        hist_v = torch.zeros((B, n_train_v), dtype=torch.float16, device=device)
        for t in range(1, L):
            hist_v = hist_v + A_fp16[b_pos[:, t - 1]]  # [B, V]
            scores = torch.matmul(hist_v, At_fp16).float() + pop_prior.unsqueeze(0)  # [B, U]
            scores[b_idx.unsqueeze(1), b_pos[:, :t]] = -1e9
            tgt_s = scores.gather(1, b_pos[:, t : t + 1])
            ranks_mat[start:end, t] = ((scores > tgt_s).sum(dim=-1) + 1).cpu()

    return summarize_rank_matrix(
        ranks_mat=ranks_mat,
        topk_list=TOPK_REAL,
        weights_mat=test["engagement_weight"],
        high_value_mat=test["high_value_label"],
    )


def _train_single_neural_run(
    variant: Dict[str, Any],
    seed: int,
    bundle_path: str,
    gpu_id: int,
    epochs: int,
) -> Dict[str, Any]:
    """Train and evaluate one (variant, seed) run on an assigned GPU."""
    _set_seed(seed)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    data_cfg: DataConfig = bundle["data_cfg"]
    user_features: torch.Tensor = bundle["user_features"]

    mcfg = ModelConfig(
        d_model=192,
        n_heads=6,
        n_enc_layers=2,
        n_dec_layers=2,
        d_ff=384,
        dropout=0.15,
        user_emb_dim=128,
        use_prefix=variant.get("use_prefix", True),
        use_seq_uid=variant.get("use_seq_uid", True),
        use_seq_uid_table=False,
        causal_mask=True,
        stop_grad=variant.get("stop_grad", True),
        use_engagement_tier=variant.get("use_engagement_tier", False),
        num_engagement_tiers=3,
    )
    lcfg = LossConfig(
        lambda_infonce=variant.get("lambda_infonce", 1.0),
        lambda_bce=variant.get("lambda_bce", 0.35),
        lambda_uid_reg=variant.get("lambda_uid_reg", 0.20),
        infonce_temp=0.07,
        num_inbatch_neg_cap=2048,
        all_gather_negatives=False,
        bce_pos_weight=2.0,
        use_value_weights=variant.get("use_value_weights", False),
        lambda_value_head=variant.get("lambda_value_head", 0.0),
    )

    if variant["arch"] == "two_tower_meanpool":
        model: nn.Module = TwoTowerMeanPoolModel(data_cfg, mcfg, user_features=user_features).to(device)
    else:
        model = NURTransformer(data_cfg, mcfg, user_features=user_features).to(device)

    loss_fn = NURJointLoss(lcfg, stop_grad=mcfg.stop_grad)

    train_ds = KuaiRandColdStartDataset(bundle["train"])
    val_ds = KuaiRandColdStartDataset(bundle["val"])
    test_ds = KuaiRandColdStartDataset(bundle["test"])

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=8.0e-4, weight_decay=5e-2)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(total_steps * 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_metric = -1.0
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                out = model(b_dev)
                losses = loss_fn(model, out, b_dev)
                loss = losses["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            val_res = evaluate_retrieval(
                model, val_loader, device=device, topk_list=TOPK_REAL, bf16=True
            )
            # Select checkpoint on validation value-weighted NDCG@50 for value model, else overall recall@50
            val_score = (
                val_res["overall"].get("value_weighted_ndcg@50", val_res["overall"]["ndcg@50"])
                if variant.get("use_value_weights", False)
                else val_res["overall"]["recall@50"]
            )
            if val_score > best_val_metric:
                best_val_metric = val_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_res = evaluate_retrieval(
        model, test_loader, device=device, topk_list=TOPK_REAL, bf16=True
    )
    wall_sec = time.perf_counter() - t0
    print(
        f"[GPU {gpu_id}] {variant['name']:20s} seed={seed} | "
        f"R@50={test_res['overall']['recall@50']*100:5.2f}% | "
        f"NDCG@50={test_res['overall']['ndcg@50']*100:5.2f}% | "
        f"Zero@50={test_res['buckets']['zero_interaction']['recall@50']*100:5.2f}% | "
        f"Warm@50={test_res['buckets']['warm_diffusion']['recall@50']*100:5.2f}% | "
        f"HV@50={test_res['buckets']['high_value_users']['recall@50']*100:5.2f}% | "
        f"VW-NDCG@50={test_res['overall']['value_weighted_ndcg@50']*100:5.2f}% | "
        f"wall={wall_sec:.1f}s",
        flush=True,
    )
    return {
        "name": variant["name"],
        "seed": seed,
        "wall_sec": round(wall_sec, 2),
        "test": test_res,
    }


def _agg_mean_std(vals: List[float]) -> Dict[str, float]:
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
    }


def _aggregate_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate multi-seed evaluation dicts into mean ± std structure."""
    first = runs[0]["test"]
    out: Dict[str, Any] = {
        "num_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "overall": {},
        "buckets": {},
        "step_trajectory": [],
        "representation_health": {},
    }
    for k in first["overall"]:
        if isinstance(first["overall"][k], (int, float)):
            out["overall"][k] = _agg_mean_std([r["test"]["overall"][k] for r in runs])

    for bname, bdict in first["buckets"].items():
        out["buckets"][bname] = {}
        for k, v in bdict.items():
            if isinstance(v, (int, float)):
                out["buckets"][bname][k] = _agg_mean_std(
                    [r["test"]["buckets"][bname][k] for r in runs]
                )

    for step_idx in range(len(first["step_trajectory"])):
        row: Dict[str, Any] = {"step": step_idx}
        for k, v in first["step_trajectory"][step_idx].items():
            if k != "step" and isinstance(v, (int, float)):
                row[k] = _agg_mean_std(
                    [r["test"]["step_trajectory"][step_idx][k] for r in runs]
                )
        out["step_trajectory"].append(row)

    for k, v in first.get("representation_health", {}).items():
        if isinstance(v, (int, float)):
            out["representation_health"][k] = _agg_mean_std(
                [r["test"]["representation_health"][k] for r in runs]
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--cache-path", type=str, default="/tmp/kuairand_pure_bundle.pt")
    parser.add_argument("--out-file", type=str, default="results/kuairand_benchmark.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 2026])
    args = parser.parse_args()

    t_suite = time.perf_counter()
    print(f"=== Track C+D: Building leak-free KuaiRand-Pure bundle from {args.data_dir} ===", flush=True)
    bundle = build_kuairand_coldstart_bundle(
        data_dir=args.data_dir,
        cache_path=args.cache_path,
        seq_len=12,
        num_exposed_negatives=8,
    )
    meta = bundle["meta"]
    print(f"Bundle ready: {json.dumps(meta, indent=2)}", flush=True)

    device0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("--- Evaluating non-neural baselines (Popularity & ItemCF Co-occurrence) ---", flush=True)
    pop_res = evaluate_popularity_baseline(bundle)
    print(
        f"[Baseline] popularity           | R@50={pop_res['overall']['recall@50']*100:5.2f}% | "
        f"Zero@50={pop_res['buckets']['zero_interaction']['recall@50']*100:5.2f}% | "
        f"Warm@50={pop_res['buckets']['warm_diffusion']['recall@50']*100:5.2f}%",
        flush=True,
    )
    itemcf_res = evaluate_itemcf_baseline(bundle, device=device0)
    print(
        f"[Baseline] itemcf_cooccur       | R@50={itemcf_res['overall']['recall@50']*100:5.2f}% | "
        f"Zero@50={itemcf_res['buckets']['zero_interaction']['recall@50']*100:5.2f}% | "
        f"Warm@50={itemcf_res['buckets']['warm_diffusion']['recall@50']*100:5.2f}%",
        flush=True,
    )

    variants = [
        {
            "name": "content_only",
            "description": "Static Content-Prefix Tower (no sequential user history)",
            "arch": "nur",
            "use_prefix": True,
            "use_seq_uid": False,
            "lambda_bce": 0.35,
            "lambda_uid_reg": 0.20,
        },
        {
            "name": "two_tower_meanpool",
            "description": "Two-Tower + Causal Mean-Pool Warmup (non-autoregressive)",
            "arch": "two_tower_meanpool",
            "use_prefix": True,
            "use_seq_uid": True,
            "lambda_bce": 0.35,
            "lambda_uid_reg": 0.20,
        },
        {
            "name": "nur_no_prefix",
            "description": "NUR Causal UID Decoder without Content Prefix",
            "arch": "nur",
            "use_prefix": False,
            "use_seq_uid": True,
            "lambda_bce": 0.35,
            "lambda_uid_reg": 0.20,
        },
        {
            "name": "nur_no_exposed_bce",
            "description": "NUR without Real Exposed Non-Clicked Negatives (lambda_bce=0)",
            "arch": "nur",
            "use_prefix": True,
            "use_seq_uid": True,
            "lambda_bce": 0.0,
            "lambda_uid_reg": 0.20,
        },
        {
            "name": "nur_full",
            "description": "Full NUR (Content-Prefix + Causal UID + InfoNCE + Real Exposed BCE + Stop-Grad)",
            "arch": "nur",
            "use_prefix": True,
            "use_seq_uid": True,
            "lambda_bce": 0.35,
            "lambda_uid_reg": 0.20,
        },
        {
            "name": "nur_value_iaa",
            "description": "Value-Weighted Multi-Objective NUR (Engagement-Tier Tokens + Value Weights + High-Value Head)",
            "arch": "nur",
            "use_prefix": True,
            "use_seq_uid": True,
            "lambda_bce": 0.35,
            "lambda_uid_reg": 0.20,
            "use_engagement_tier": True,
            "use_value_weights": True,
            "lambda_value_head": 0.25,
        },
    ]

    num_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    jobs: List[Tuple[Dict[str, Any], int]] = [
        (v, s) for v in variants for s in args.seeds
    ]

    # Parallelize across all available GPUs using spawn context
    raw_runs: Dict[str, List[Dict[str, Any]]] = {v["name"]: [] for v in variants}
    mp_ctx = torch.multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_gpus, mp_context=mp_ctx
    ) as ex:
        futures = []
        for idx, (v, s) in enumerate(jobs):
            gpu_id = idx % num_gpus
            futures.append(
                ex.submit(
                    _train_single_neural_run,
                    v,
                    s,
                    args.cache_path,
                    gpu_id,
                    args.epochs,
                )
            )
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            raw_runs[res["name"]].append(res)

    summary_methods: Dict[str, Any] = {
        "popularity": {
            "description": "Global train positive frequency ranking",
            **_aggregate_runs([{"name": "popularity", "seed": 0, "test": pop_res}]),
        },
        "itemcf_cooccur": {
            "description": "Sparse User-User Cosine Co-occurrence (train videos only; Popularity at t=0)",
            **_aggregate_runs([{"name": "itemcf_cooccur", "seed": 0, "test": itemcf_res}]),
        },
    }
    for v in variants:
        runs = sorted(raw_runs[v["name"]], key=lambda x: x["seed"])
        summary_methods[v["name"]] = {
            "description": v["description"],
            **_aggregate_runs(runs),
        }

    method_order = [
        "popularity",
        "itemcf_cooccur",
        "content_only",
        "two_tower_meanpool",
        "nur_no_prefix",
        "nur_no_exposed_bce",
        "nur_full",
        "nur_value_iaa",
    ]

    out_payload = {
        "suite_meta": {
            **meta,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "num_gpus_used": num_gpus,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "topk_list": TOPK_REAL,
            "suite_wall_sec": round(time.perf_counter() - t_suite, 2),
        },
        "method_order": method_order,
        "methods": summary_methods,
    }

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"=== Saved KuaiRand Track C+D benchmark -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
