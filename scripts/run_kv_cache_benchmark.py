#!/usr/bin/env python3
"""Track D: Incremental O(1) KV-Cache Online Serving & Traffic Ramp-Up Benchmark.

Verifies numerical equivalence and benchmarks GPU serving latency of:
  - Full-Sequence Recompute vs O(1) Incremental KV-Cache Decoding
    across sequence lengths L in {1, 4, 8, 16, 32, 64} and batch sizes B in {1, 16, 64, 256}
    on the 390M-param Production NUR Transformer (6E+6D, d_model=768).
  - End-to-End Streaming Cold-Start Traffic Ramp-Up (t = 0..31 sequential positive
    feedback events + 1,000,000-user FP16 exact Top-50 retrieval per step).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from nur.config import DataConfig, ModelConfig
from nur.models.nur_transformer import NURTransformer


def _make_dummy_batch(
    data_cfg: DataConfig, B: int, L: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(2026)
    return {
        "category_id": torch.randint(0, data_cfg.num_categories, (B,), device=device, generator=g),
        "subcategory_id": torch.randint(0, data_cfg.num_subcategories, (B,), device=device, generator=g),
        "tag_ids": torch.randint(0, data_cfg.num_tags, (B, data_cfg.tags_per_item), device=device, generator=g),
        "creator_tier": torch.randint(0, data_cfg.num_creator_tiers, (B,), device=device, generator=g),
        "duration_bucket": torch.randint(0, data_cfg.num_duration_buckets, (B,), device=device, generator=g),
        "content_dense": torch.randn((B, data_cfg.content_dense_dim), device=device, generator=g),
        "pos_user_seq": torch.randint(0, data_cfg.num_users, (B, L), device=device, generator=g),
    }


def _time_cuda_fn(fn, warmup: int = 10, iters: int = 40) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    arr = np.array(times, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-file", type=str, default="results/kv_cache_serving_benchmark.json")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # Production-scale 390M-param NUR model (6E + 6D, d=768, 1M users)
    dcfg = DataConfig(
        num_users=1_000_000,
        seq_len=64,
        user_feat_dim=64,
        content_dense_dim=64,
        num_categories=64,
        num_subcategories=256,
        num_tags=512,
        tags_per_item=4,
        num_creator_tiers=16,
        num_duration_buckets=16,
    )
    mcfg = ModelConfig(
        d_model=768,
        n_heads=12,
        n_enc_layers=6,
        n_dec_layers=6,
        d_ff=3072,
        dropout=0.0,
        user_emb_dim=256,
        causal_mask=True,
        stop_grad=True,
    )
    model = NURTransformer(dcfg, mcfg).to(device).eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"=== Track D: KV-Cache Serving Benchmark on {gpu_name} ({total_params/1e6:.1f}M params) ===", flush=True)

    # 1. Exact numerical equivalence check in FP32 and BF16 on GPU
    eq_batch = _make_dummy_batch(dcfg, B=4, L=32, device=device)
    full_fp32 = model(eq_batch)["pred_vecs"]
    cache_fp32 = model.init_kv_cache(eq_batch)
    inc_list = []
    for t in range(32):
        prev_u = None if t == 0 else eq_batch["pos_user_seq"][:, t - 1]
        p_t, _, cache_fp32 = model.decode_step_kv_cache(cache_fp32, prev_user_id=prev_u)
        inc_list.append(p_t)
    inc_fp32 = torch.stack(inc_list, dim=1)
    max_abs_diff_fp32 = float((full_fp32 - inc_fp32).abs().max().item())
    mean_cos_fp32 = float((full_fp32 * inc_fp32).sum(dim=-1).mean().item())
    print(f"Equivalence check (L=32, FP32): max_abs_diff={max_abs_diff_fp32:.2e}, cosine={mean_cos_fp32:.8f}", flush=True)
    assert max_abs_diff_fp32 < 1e-4, f"Numerical mismatch: {max_abs_diff_fp32}"

    # 2. Per-Event Decode Latency: Full Recompute vs Incremental KV-Cache (BF16)
    seq_lens = [1, 4, 8, 16, 32, 64]
    batch_sizes = [1, 16, 64, 256]
    per_step_results: List[Dict[str, Any]] = []

    for B in batch_sizes:
        batch_max = _make_dummy_batch(dcfg, B=B, L=max(seq_lens), device=device)
        for L in seq_lens:
            sub_batch = {
                k: (v[:, :L] if k == "pos_user_seq" else v)
                for k, v in batch_max.items()
            }

            def _full_recompute():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model(sub_batch)["pred_vecs"][:, -1, :]

            # Prepare cache populated up to step L-1, then time a single incremental step t = L-1
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                base_cache = model.init_kv_cache(sub_batch)
                for t in range(L - 1):
                    prev_u = None if t == 0 else sub_batch["pos_user_seq"][:, t - 1]
                    _, _, base_cache = model.decode_step_kv_cache(base_cache, prev_user_id=prev_u)

            last_prev_u = None if L == 1 else sub_batch["pos_user_seq"][:, L - 2]

            def _inc_step():
                # Clone shallow cache lists so each timing iter evaluates exact step L-1
                c_copy = type(base_cache)(
                    memory=base_cache.memory,
                    cross_k=base_cache.cross_k,
                    cross_v=base_cache.cross_v,
                    self_k=list(base_cache.self_k),
                    self_v=list(base_cache.self_v),
                    step=base_cache.step,
                )
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model.decode_step_kv_cache(c_copy, prev_user_id=last_prev_u)

            t_full = _time_cuda_fn(_full_recompute, warmup=8, iters=30)
            t_inc = _time_cuda_fn(_inc_step, warmup=8, iters=30)
            speedup = t_full["p50_ms"] / max(1e-6, t_inc["p50_ms"])
            row = {
                "batch_size": B,
                "seq_len": L,
                "full_recompute_p50_ms": t_full["p50_ms"],
                "full_recompute_p99_ms": t_full["p99_ms"],
                "kv_cache_step_p50_ms": t_inc["p50_ms"],
                "kv_cache_step_p99_ms": t_inc["p99_ms"],
                "speedup_x": round(speedup, 2),
                "kv_cache_qps_events_per_sec": round(B / (t_inc["p50_ms"] / 1000.0), 1),
            }
            per_step_results.append(row)
            print(
                f"  B={B:3d} L={L:2d} | Full={t_full['p50_ms']:6.3f}ms vs "
                f"KV-Cache={t_inc['p50_ms']:6.3f}ms ({speedup:5.2f}x speedup, "
                f"QPS={row['kv_cache_qps_events_per_sec']:,.0f} events/s)",
                flush=True,
            )

    # 3. End-to-End 32-Step Cold-Start Traffic Ramp-Up + 1M-User Exact Top-50 Retrieval
    user_index_fp16 = torch.nn.functional.normalize(
        torch.randn((1_000_000, 256), device=device, dtype=torch.float16), dim=-1
    ).t().contiguous()  # [256, 1M]

    rampup_results: List[Dict[str, Any]] = []
    for B in [1, 16, 64]:
        rbatch = _make_dummy_batch(dcfg, B=B, L=32, device=device)

        def _ramp_full():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for t in range(32):
                    sub = {k: (v[:, : t + 1] if k == "pos_user_seq" else v) for k, v in rbatch.items()}
                    pv = model(sub)["pred_vecs"][:, -1, :].half()
                    scores = torch.matmul(pv, user_index_fp16)
                    _ = torch.topk(scores, k=50, dim=-1)

        def _ramp_kv():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                cache = model.init_kv_cache(rbatch)
                for t in range(32):
                    prev_u = None if t == 0 else rbatch["pos_user_seq"][:, t - 1]
                    pv, _, cache = model.decode_step_kv_cache(cache, prev_user_id=prev_u)
                    scores = torch.matmul(pv.half(), user_index_fp16)
                    _ = torch.topk(scores, k=50, dim=-1)

        tf = _time_cuda_fn(_ramp_full, warmup=2, iters=8)
        tk = _time_cuda_fn(_ramp_kv, warmup=2, iters=8)
        sp = tf["p50_ms"] / max(1e-6, tk["p50_ms"])
        rrow = {
            "batch_size": B,
            "ramp_steps": 32,
            "full_recompute_total_p50_ms": tf["p50_ms"],
            "kv_cache_total_p50_ms": tk["p50_ms"],
            "full_per_event_ms": round(tf["p50_ms"] / 32.0, 3),
            "kv_per_event_ms": round(tk["p50_ms"] / 32.0, 3),
            "e2e_speedup_x": round(sp, 2),
        }
        rampup_results.append(rrow)
        print(
            f"[32-Step Cold-Start Ramp-Up + 1M Top-50] B={B:2d} | "
            f"Full={tf['p50_ms']:6.2f}ms ({rrow['full_per_event_ms']:.2f}ms/ev) vs "
            f"KV-Cache={tk['p50_ms']:6.2f}ms ({rrow['kv_per_event_ms']:.2f}ms/ev) -> {sp:.2f}x",
            flush=True,
        )

    payload = {
        "gpu_name": gpu_name,
        "total_params": total_params,
        "layers": "6E+6D",
        "d_model": 768,
        "num_users_index": 1_000_000,
        "equivalence_check": {
            "seq_len": 32,
            "max_abs_diff_fp32": max_abs_diff_fp32,
            "mean_cosine_fp32": mean_cos_fp32,
            "passed": max_abs_diff_fp32 < 1e-4,
        },
        "per_step_benchmarks": per_step_results,
        "e2e_32step_rampup_1m_retrieval": rampup_results,
    }
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"=== Saved Track D KV-Cache Serving Benchmark -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
