#!/usr/bin/env python3
"""High-Scale Multi-GPU DDP & Million-User Serving Benchmark for Next-User Retrieval.

Supports two modes:
  1. `--mode ddp` (run via torchrun --standalone --nproc_per_node=N):
     Benchmarks large-scale NUR Transformer Encoder-Decoder (1M user catalog,
     6E+6D layers, d_model=768) with DDP + cross-GPU all-gather InfoNCE.
  2. `--mode retrieval` (single GPU):
     Benchmarks end-to-end cold-start inference + exact Top-K retrieval over 1,000,000 users
     in GPU HBM (P50 / P95 / P99 latency, QPS, achieved HBM bandwidth).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from nur.config import DataConfig, LossConfig, ModelConfig
from nur.data.synthetic import LargeScaleSyntheticNURDataset
from nur.losses.joint_loss import NURJointLoss
from nur.models.nur_transformer import NURTransformer


def _init_ddp() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank
    torch.cuda.set_device(0)
    return 0, 1, 0


def run_ddp_benchmark(spec: Dict[str, Any], args: argparse.Namespace) -> None:
    rank, world_size, local_rank = _init_ddp()
    device = torch.device(f"cuda:{local_rank}")

    use_bf16 = args.precision == "bf16"
    # True IEEE FP32 when benchmarking fp32; enable TF32/BF16 Tensor Cores for bf16
    torch.backends.cuda.matmul.allow_tf32 = use_bf16
    torch.backends.cudnn.allow_tf32 = use_bf16
    torch.cuda.reset_peak_memory_stats(device)

    data_cfg = DataConfig(
        num_users=int(spec["num_users"]),
        seq_len=int(spec["seq_len"]),
        user_feat_dim=int(spec["user_feat_dim"]),
        content_dense_dim=int(spec["content_dense_dim"]),
    )
    model_cfg = ModelConfig(
        d_model=int(spec["d_model"]),
        n_heads=int(spec["n_heads"]),
        n_enc_layers=int(spec["n_enc_layers"]),
        n_dec_layers=int(spec["n_dec_layers"]),
        d_ff=int(spec["d_ff"]),
        dropout=float(spec["dropout"]),
        user_emb_dim=int(spec["user_emb_dim"]),
        use_prefix=True,
        use_seq_uid=True,
        causal_mask=True,
        stop_grad=True,
    )
    loss_cfg = LossConfig(
        lambda_infonce=1.0,
        lambda_bce=1.2,
        lambda_uid_reg=2.0,
        infonce_temp=0.07,
        num_inbatch_neg_cap=int(spec["infonce_neg_cap"]),
        all_gather_negatives=(world_size > 1),
    )

    dataset = LargeScaleSyntheticNURDataset(
        num_items=int(spec["num_items"]),
        num_users=data_cfg.num_users,
        seq_len=data_cfg.seq_len,
        cfg=data_cfg,
        seed=2026,
    )
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=42)
        if world_size > 1
        else None
    )
    per_gpu_bs = int(args.batch_size or spec["per_gpu_batch_size"])
    loader = DataLoader(
        dataset,
        batch_size=per_gpu_bs,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    torch.manual_seed(42)
    user_feats = F.normalize(
        torch.randn((data_cfg.num_users, data_cfg.user_feat_dim), dtype=torch.float16),
        dim=-1,
    )
    model = NURTransformer(data_cfg, model_cfg, user_features=user_feats).to(device)

    # Freeze strictly detached/unused ablation params so DDP runs with find_unused_parameters=False
    # and zero wasted AllReduce bandwidth on stop-gradient target tables!
    model.prefix_encoder.mask_prefix_tokens.requires_grad_(False)
    model.mask_uid_token.requires_grad_(False)
    model.user_tower.feat_proj.requires_grad_(False)
    model.user_tower.target_adapter.requires_grad_(False)
    model.user_tower.target_uid_emb.requires_grad_(False)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if args.compile:
        model = torch.compile(model)

    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )

    criterion = NURJointLoss(loss_cfg=loss_cfg, stop_grad=True).to(device)
    trainable_param_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_param_list, lr=5e-4, weight_decay=1e-2, fused=True)

    warmup_steps = int(spec["warmup_steps"])
    measure_steps = int(spec["measure_steps"])
    total_steps = warmup_steps + measure_steps

    it = iter(loader)
    step_times_ms: List[float] = []
    last_loss = 0.0

    model.train()
    for step in range(total_steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        batch_dev = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }

        if step == warmup_steps:
            torch.cuda.synchronize(device)
            if world_size > 1:
                dist.barrier()

        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(batch_dev)
            losses = criterion(model, out, batch_dev)
        losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(trainable_param_list, 1.0)
        optimizer.step()
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        last_loss = float(losses["total_loss"].detach().item())
        if step >= warmup_steps:
            step_times_ms.append(dt_ms)

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    gpu_name = torch.cuda.get_device_name(device)

    if rank == 0:
        arr = np.asarray(step_times_ms, dtype=np.float64)
        med_ms = float(np.median(arr))
        p95_ms = float(np.percentile(arr, 95))
        mean_ms = float(arr.mean())
        global_bs = per_gpu_bs * world_size
        global_items_per_sec = global_bs / (mean_ms / 1000.0)
        global_steps_per_sec = (global_bs * data_cfg.seq_len) / (mean_ms / 1000.0)

        record = {
            "label": args.label,
            "world_size": world_size,
            "gpu_name": gpu_name,
            "precision": args.precision,
            "compiled": bool(args.compile),
            "num_users": data_cfg.num_users,
            "seq_len": data_cfg.seq_len,
            "d_model": model_cfg.d_model,
            "layers": f"{model_cfg.n_enc_layers}E+{model_cfg.n_dec_layers}D",
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "per_gpu_batch_size": per_gpu_bs,
            "global_batch_size": global_bs,
            "global_user_positions_per_step": global_bs * data_cfg.seq_len,
            "infonce_neg_cap": loss_cfg.num_inbatch_neg_cap,
            "all_gather_negatives": loss_cfg.all_gather_negatives,
            "step_time_mean_ms": round(mean_ms, 2),
            "step_time_median_ms": round(med_ms, 2),
            "step_time_p95_ms": round(p95_ms, 2),
            "global_items_per_sec": round(global_items_per_sec, 1),
            "global_user_positions_per_sec": round(global_steps_per_sec, 1),
            "peak_vram_gb_per_gpu": round(peak_vram_gb, 3),
            "last_loss": round(last_loss, 4),
        }
        Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_file).write_text(json.dumps(record, indent=2))
        print(
            f"[DDP Scale | {args.label}] {world_size}x {gpu_name} | {args.precision} "
            f"compile={args.compile} | global_bs={global_bs} | "
            f"step={mean_ms:.2f} ms (p95={p95_ms:.2f} ms) | "
            f"{global_items_per_sec:,.1f} items/s ({global_steps_per_sec:,.0f} user-steps/s) | "
            f"VRAM={peak_vram_gb:.2f} GB",
            flush=True,
        )

    if world_size > 1:
        dist.destroy_process_group()


@torch.no_grad()
def run_retrieval_latency_benchmark(spec: Dict[str, Any], args: argparse.Namespace) -> None:
    """Benchmark end-to-end Zero-Interaction Cold-Start Forward + Exact 1M-User Top-K Retrieval."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True

    num_users = int(spec["num_users"])
    emb_dim = int(spec["user_emb_dim"])
    topk = int(spec["retrieval_topk"])

    data_cfg = DataConfig(
        num_users=num_users,
        seq_len=1,
        user_feat_dim=int(spec["user_feat_dim"]),
        content_dense_dim=int(spec["content_dense_dim"]),
    )
    model_cfg = ModelConfig(
        d_model=int(spec["d_model"]),
        n_heads=int(spec["n_heads"]),
        n_enc_layers=int(spec["n_enc_layers"]),
        n_dec_layers=int(spec["n_dec_layers"]),
        d_ff=int(spec["d_ff"]),
        dropout=0.0,
        user_emb_dim=emb_dim,
    )
    model = NURTransformer(data_cfg, model_cfg, user_features=None).to(device).eval()
    user_index_bf16 = F.normalize(
        torch.randn((num_users, emb_dim), device=device, dtype=torch.bfloat16), dim=-1
    )
    user_index_t = user_index_bf16.t().contiguous()
    index_bytes = user_index_bf16.numel() * user_index_bf16.element_size()

    results: List[Dict[str, Any]] = []
    gpu_name = torch.cuda.get_device_name(device)

    for bs in spec["retrieval_batch_sizes"]:
        bs = int(bs)
        batch = {
            "category_id": torch.randint(0, data_cfg.num_categories, (bs,), device=device),
            "subcategory_id": torch.randint(0, data_cfg.num_subcategories, (bs,), device=device),
            "tag_ids": torch.randint(0, data_cfg.num_tags, (bs, data_cfg.tags_per_item), device=device),
            "creator_tier": torch.randint(0, data_cfg.num_creator_tiers, (bs,), device=device),
            "duration_bucket": torch.randint(0, data_cfg.num_duration_buckets, (bs,), device=device),
            "content_dense": F.normalize(
                torch.randn((bs, data_cfg.content_dense_dim), device=device), dim=-1
            ),
            "pos_user_seq": torch.zeros((bs, 1), dtype=torch.long, device=device),
        }

        for _ in range(15):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                q = model(batch)["pred_vecs"][:, 0, :].to(torch.bfloat16)
                scores = torch.matmul(q, user_index_t)
                _ = torch.topk(scores, k=topk, dim=-1)
        torch.cuda.synchronize(device)

        e2e_ms: List[float] = []
        ann_only_ms: List[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                q = model(batch)["pred_vecs"][:, 0, :].to(torch.bfloat16)
                torch.cuda.synchronize(device)
                t_ann = time.perf_counter()
                scores = torch.matmul(q, user_index_t)
                _ = torch.topk(scores, k=topk, dim=-1)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            e2e_ms.append((t1 - t0) * 1000.0)
            ann_only_ms.append((t1 - t_ann) * 1000.0)

        e2e_arr = np.asarray(e2e_ms)
        ann_arr = np.asarray(ann_only_ms)
        med_e2e = float(np.median(e2e_arr))
        med_ann = float(np.median(ann_arr))
        qps = bs / (med_e2e / 1000.0)
        approx_bytes = index_bytes + bs * num_users * 2 * 2
        eff_bw_gbs = (approx_bytes / 1e9) / (med_ann / 1000.0)

        row = {
            "batch_size": bs,
            "num_users": num_users,
            "emb_dim": emb_dim,
            "topk": topk,
            "e2e_p50_ms": round(med_e2e, 3),
            "e2e_p95_ms": round(float(np.percentile(e2e_arr, 95)), 3),
            "e2e_p99_ms": round(float(np.percentile(e2e_arr, 99)), 3),
            "ann_topk_p50_ms": round(med_ann, 3),
            "qps_items_per_sec": round(qps, 1),
            "effective_hbm_bw_gbs": round(eff_bw_gbs, 1),
        }
        results.append(row)
        print(
            f"[1M-User Retrieval | {gpu_name}] B={bs:4d} | "
            f"E2E P50={row['e2e_p50_ms']:.2f}ms P99={row['e2e_p99_ms']:.2f}ms | "
            f"ANN+Top{topk}={row['ann_topk_p50_ms']:.2f}ms | "
            f"QPS={row['qps_items_per_sec']:,.1f} items/s | "
            f"Eff.HBM={row['effective_hbm_bw_gbs']:,.1f} GB/s",
            flush=True,
        )

    payload = {
        "gpu_name": gpu_name,
        "num_users": num_users,
        "emb_dim": emb_dim,
        "index_size_mb": round(index_bytes / (1024**2), 2),
        "topk": topk,
        "benchmarks": results,
    }
    Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_file).write_text(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/scale_8gpu_b200.yaml")
    parser.add_argument("--mode", choices=["ddp", "retrieval"], required=True)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--label", type=str, default="run")
    parser.add_argument("--out-file", type=str, required=True)
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.config).read_text())
    if args.mode == "ddp":
        run_ddp_benchmark(spec, args)
    else:
        run_retrieval_latency_benchmark(spec, args)


if __name__ == "__main__":
    main()
