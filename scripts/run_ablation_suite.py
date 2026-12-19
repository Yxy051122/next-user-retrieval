#!/usr/bin/env python3
"""Run the full 7-configuration x 3-seed Next-User Retrieval ablation suite.

Automatically distributes the 21 independent runs across all visible GPUs (e.g., 8x NVIDIA B200)
for rapid parallel execution, then aggregates mean +/- std across seeds for overall metrics,
cold-start buckets (Zero-Interaction vs Existing-Interaction / Early Warm-Up / Warm Diffusion),
and representation health diagnostics.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import yaml

from nur.config import DataConfig, LossConfig, ModelConfig, RunConfig, TrainConfig
from nur.data.synthetic import build_synthetic_world
from nur.engine.trainer import run_single_experiment


def _build_run_configs(spec: Dict[str, Any]) -> List[RunConfig]:
    data_cfg = DataConfig(**spec["data"])
    seeds = spec["seeds"]
    runs: List[RunConfig] = []

    for cfg_entry in spec["configurations"]:
        m_dict = {**spec["base_model"], **cfg_entry.get("model_overrides", {})}
        l_dict = {**spec["base_loss"], **cfg_entry.get("loss_overrides", {})}
        for seed in seeds:
            t_dict = {**spec["train"], "seed": int(seed)}
            runs.append(
                RunConfig(
                    name=cfg_entry["name"],
                    description=cfg_entry["description"],
                    data=data_cfg,
                    model=ModelConfig(**m_dict),
                    loss=LossConfig(**l_dict),
                    train=TrainConfig(**t_dict),
                )
            )
    return runs


def _gpu_worker(
    gpu_id: int,
    assigned_runs: List[RunConfig],
    world_path: str,
    out_dir: str,
) -> None:
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    world = torch.load(world_path, map_location="cpu", weights_only=False)

    for run_cfg in assigned_runs:
        result = run_single_experiment(
            run_cfg=run_cfg,
            world=world,
            device=device,
            verbose=True,
        )
        out_file = Path(out_dir) / f"run_{run_cfg.name}_seed{run_cfg.train.seed}.json"
        out_file.write_text(json.dumps(result, indent=2))


def _agg(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def aggregate_results(
    runs: List[Dict[str, Any]],
    config_order: List[str],
) -> Dict[str, Any]:
    by_cfg: Dict[str, List[Dict[str, Any]]] = {name: [] for name in config_order}
    for r in runs:
        by_cfg[r["config_name"]].append(r)

    summary_configs: Dict[str, Any] = {}
    for name in config_order:
        group = sorted(by_cfg[name], key=lambda x: x["seed"])
        if not group:
            continue
        desc = group[0]["description"]
        L = group[0]["test_metrics"]["seq_len"]

        overall_keys = ["recall@1", "recall@5", "recall@10", "recall@20", "ndcg@5", "ndcg@10", "mrr"]
        bucket_names = ["zero_interaction", "existing_interaction", "early_warmup", "warm_diffusion"]
        health_keys = ["user_effective_rank", "pred_effective_rank", "user_uniformity", "alignment_l2_sq"]

        overall_agg = {
            k: _agg([r["test_metrics"]["overall"][k] for r in group]) for k in overall_keys
        }
        buckets_agg = {
            b: {
                k: _agg([r["test_metrics"]["buckets"][b][k] for r in group])
                for k in ["recall@1", "recall@5", "recall@10", "ndcg@5", "mrr"]
            }
            for b in bucket_names
        }
        step_traj_agg = [
            {
                "step": t,
                "recall@5": _agg([r["test_metrics"]["step_trajectory"][t]["recall@5"] for r in group]),
                "ndcg@5": _agg([r["test_metrics"]["step_trajectory"][t]["ndcg@5"] for r in group]),
            }
            for t in range(L)
        ]
        health_agg = {
            k: _agg([r["test_metrics"]["representation_health"][k] for r in group])
            for k in health_keys
        }
        sys_agg = {
            "gpu_name": group[0]["system"]["gpu_name"],
            "num_params": group[0]["system"]["num_params"],
            "train_wall_sec": _agg([r["system"]["train_wall_sec"] for r in group]),
            "avg_items_per_sec": _agg([r["system"]["avg_items_per_sec"] for r in group]),
            "peak_vram_gb": _agg([r["system"]["peak_vram_gb"] for r in group]),
        }

        summary_configs[name] = {
            "description": desc,
            "num_seeds": len(group),
            "seeds": [r["seed"] for r in group],
            "overall": overall_agg,
            "buckets": buckets_agg,
            "step_trajectory": step_traj_agg,
            "representation_health": health_agg,
            "system": sys_agg,
        }

    # Compute delta vs full_model for easy reporting
    if "full_model" in summary_configs:
        base_r5 = summary_configs["full_model"]["overall"]["recall@5"]["mean"]
        base_zero = summary_configs["full_model"]["buckets"]["zero_interaction"]["recall@5"]["mean"]
        base_exist = summary_configs["full_model"]["buckets"]["existing_interaction"]["recall@5"]["mean"]
        for name, entry in summary_configs.items():
            entry["delta_vs_full"] = {
                "overall_recall@5_pp": (entry["overall"]["recall@5"]["mean"] - base_r5) * 100.0,
                "zero_interaction_recall@5_pp": (
                    entry["buckets"]["zero_interaction"]["recall@5"]["mean"] - base_zero
                ) * 100.0,
                "existing_interaction_recall@5_pp": (
                    entry["buckets"]["existing_interaction"]["recall@5"]["mean"] - base_exist
                ) * 100.0,
            }

    return {
        "config_order": config_order,
        "configs": summary_configs,
    }


def print_markdown_summary(summary: Dict[str, Any]) -> None:
    print("\n=== 7-Config x 3-Seed Ablation Summary (Test Set, Unseen Cold-Start Items) ===\n")
    header = (
        "| Config | Overall R@5 | Δ vs Full | Zero-Inter (t=0) R@5 | Existing-Inter (t>=1) R@5 | "
        "Early (t=1..3) R@5 | Warm (t>=4) R@5 | NDCG@5 | MRR | User Eff.Rank |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    for name in summary["config_order"]:
        c = summary["configs"][name]
        o = c["overall"]
        b = c["buckets"]
        h = c["representation_health"]
        d = c["delta_vs_full"]
        print(
            f"| `{name}` | "
            f"{o['recall@5']['mean']*100:.2f} ± {o['recall@5']['std']*100:.2f}% | "
            f"{d['overall_recall@5_pp']:+.2f} pp | "
            f"{b['zero_interaction']['recall@5']['mean']*100:.2f} ± {b['zero_interaction']['recall@5']['std']*100:.2f}% | "
            f"{b['existing_interaction']['recall@5']['mean']*100:.2f} ± {b['existing_interaction']['recall@5']['std']*100:.2f}% | "
            f"{b['early_warmup']['recall@5']['mean']*100:.2f}% | "
            f"{b['warm_diffusion']['recall@5']['mean']*100:.2f}% | "
            f"{o['ndcg@5']['mean']*100:.2f}% | "
            f"{o['mrr']['mean']*100:.2f}% | "
            f"{h['user_effective_rank']['mean']:.1f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ablation_matrix.yaml")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--max-gpus", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw_runs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    spec = yaml.safe_load(Path(args.config).read_text())
    run_configs = _build_run_configs(spec)
    config_order = [c["name"] for c in spec["configurations"]]

    # Build deterministic synthetic world once on GPU 0 (if available) and cache to disk
    data_cfg = DataConfig(**spec["data"])
    gen_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    print(f"Building deterministic cold-start synthetic world on {gen_device}...", flush=True)
    world = build_synthetic_world(data_cfg, device=gen_device)
    world_path = str(out_dir / "synthetic_world.pt")
    torch.save(world, world_path)
    print(
        f"World built in {time.perf_counter() - t0:.2f}s "
        f"(users={data_cfg.num_users}, train={data_cfg.num_train_items}, "
        f"val={data_cfg.num_val_items}, test={data_cfg.num_test_items}, seq_len={data_cfg.seq_len}) "
        f"| Bayes Oracle Test R@5: overall={world.oracle_test_metrics.get('overall_recall@5', 0)*100:.2f}%, "
        f"t=0={world.oracle_test_metrics.get('zero_interaction_recall@5', 0)*100:.2f}%, "
        f"t>=1={world.oracle_test_metrics.get('existing_interaction_recall@5', 0)*100:.2f}%",
        flush=True,
    )

    num_gpus = min(args.max_gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    print(f"Launching {len(run_configs)} runs across {num_gpus} GPU(s)...", flush=True)

    t_suite = time.perf_counter()
    if num_gpus == 1:
        _gpu_worker(0, run_configs, world_path, str(raw_dir))
    else:
        # Round-robin assign 21 runs across 8 GPUs (3, 3, 3, 3, 3, 2, 2, 2)
        buckets: List[List[RunConfig]] = [[] for _ in range(num_gpus)]
        for idx, rc in enumerate(run_configs):
            buckets[idx % num_gpus].append(rc)

        ctx = mp.get_context("spawn")
        procs = []
        for gpu_id in range(num_gpus):
            if not buckets[gpu_id]:
                continue
            p = ctx.Process(
                target=_gpu_worker,
                args=(gpu_id, buckets[gpu_id], world_path, str(raw_dir)),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker process exited with non-zero code {p.exitcode}")

    suite_wall = time.perf_counter() - t_suite

    # Load all run JSONs and aggregate
    all_runs: List[Dict[str, Any]] = []
    for rc in run_configs:
        f = raw_dir / f"run_{rc.name}_seed{rc.train.seed}.json"
        all_runs.append(json.loads(f.read_text()))

    summary = aggregate_results(all_runs, config_order)
    summary["suite_meta"] = {
        "total_runs": len(all_runs),
        "num_configs": len(config_order),
        "num_seeds": len(spec["seeds"]),
        "num_gpus_used": num_gpus,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "suite_wall_sec": round(suite_wall, 2),
        "data_config": spec["data"],
        "oracle_test_metrics": world.oracle_test_metrics,
    }

    (out_dir / "ablation_runs.json").write_text(json.dumps(all_runs, indent=2))
    (out_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2))
    # Clean up bulky temporary world tensor
    if os.path.exists(world_path):
        os.remove(world_path)

    print_markdown_summary(summary)
    print(f"\nCompleted all {len(all_runs)} runs in {suite_wall:.2f}s on {num_gpus}x {summary['suite_meta']['gpu_name']}.")


if __name__ == "__main__":
    main()
