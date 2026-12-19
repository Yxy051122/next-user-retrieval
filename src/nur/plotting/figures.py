"""Publication-grade Matplotlib visualizations for Next-User Retrieval experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DISPLAY_NAMES = {
    "full_model": "Full NUR Model",
    "no_prefix": "w/o Content Prefix",
    "no_seq_uid": "w/o Seq UID History",
    "no_infonce": "w/o InfoNCE Loss",
    "no_bce": "w/o Exposure BCE",
    "no_uid_reg": "w/o UID Regression",
    "no_stop_grad": "w/o Stop-Gradient",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def plot_ablation_buckets(summary: Dict[str, Any], out_path: Path) -> None:
    """Grouped bar chart: Overall, Zero-Interaction (t=0), and Existing-Interaction (t>=1) Recall@5."""
    _apply_style()
    order = summary["config_order"]
    cfgs = summary["configs"]

    labels = [DISPLAY_NAMES.get(k, k) for k in order]
    x = np.arange(len(order))
    width = 0.26

    ov_m = [cfgs[k]["overall"]["recall@5"]["mean"] * 100 for k in order]
    ov_s = [cfgs[k]["overall"]["recall@5"]["std"] * 100 for k in order]
    z0_m = [cfgs[k]["buckets"]["zero_interaction"]["recall@5"]["mean"] * 100 for k in order]
    z0_s = [cfgs[k]["buckets"]["zero_interaction"]["recall@5"]["std"] * 100 for k in order]
    ex_m = [cfgs[k]["buckets"]["existing_interaction"]["recall@5"]["mean"] * 100 for k in order]
    ex_s = [cfgs[k]["buckets"]["existing_interaction"]["recall@5"]["std"] * 100 for k in order]

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    b1 = ax.bar(x - width, ov_m, width, yerr=ov_s, capsize=3, label="Overall (t = 0..11)", color="#1f4e79")
    b2 = ax.bar(x, z0_m, width, yerr=z0_s, capsize=3, label="Zero-Interaction (t = 0, Pure Cold Start)", color="#d95f02")
    b3 = ax.bar(x + width, ex_m, width, yerr=ex_s, capsize=3, label="Existing-Interaction (t ≥ 1)", color="#1b9e77")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_ylabel("Exact Full-Catalog Recall@5 (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Next-User Retrieval: 7-Configuration × 3-Seed Ablation & Cold-Start Bucket Analysis",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9.5)
    ax.set_ylim(0, max(ov_m + z0_m + ex_m) * 1.18)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right")

    fig.savefig(out_path)
    plt.close(fig)


def plot_coldstart_trajectory(summary: Dict[str, Any], out_path: Path) -> None:
    """Step-by-step Recall@5 trajectory from t=0 (Zero-Interaction) through t=11 (Warm Diffusion)."""
    _apply_style()
    cfgs = summary["configs"]
    selected = [
        ("full_model", "#1f4e79", "o", "-"),
        ("no_prefix", "#d95f02", "s", "--"),
        ("no_seq_uid", "#1b9e77", "^", "-."),
        ("no_stop_grad", "#7570b3", "D", ":"),
        ("no_infonce", "#e7298a", "v", "--"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for key, color, marker, ls in selected:
        if key not in cfgs:
            continue
        traj = cfgs[key]["step_trajectory"]
        steps = np.array([row["step"] for row in traj])
        means = np.array([row["recall@5"]["mean"] * 100 for row in traj])
        stds = np.array([row["recall@5"]["std"] * 100 for row in traj])
        ax.plot(
            steps,
            means,
            label=DISPLAY_NAMES.get(key, key),
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.2,
            markersize=5.5,
        )
        ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.12)

    ax.axvspan(-0.35, 0.45, color="#fee8c8", alpha=0.35, label="Zero-Interaction (t=0)")
    ax.axvspan(0.55, 3.45, color="#e5f5e0", alpha=0.30, label="Early Warm-Up (t=1..3)")
    ax.axvspan(3.55, 11.35, color="#deebf7", alpha=0.22, label="Warm Diffusion (t≥4)")

    ax.set_xlabel("Interaction Step t (Number of Historical Positive-Feedback Users)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Exact Recall@5 (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Dynamic Audience Evolution: Recall@5 Trajectory Across Cold-Start Stages (Mean ± 1 SD, 3 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(range(len(cfgs[summary["config_order"][0]]["step_trajectory"])))
    ax.legend(ncol=2, frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.8, loc="upper right")

    fig.savefig(out_path)
    plt.close(fig)


def plot_representation_health(summary: Dict[str, Any], out_path: Path) -> None:
    """Two-panel diagnostic showing Stop-Gradient preventing representation collapse."""
    _apply_style()
    order = summary["config_order"]
    cfgs = summary["configs"]

    labels = [DISPLAY_NAMES.get(k, k) for k in order]
    ranks = [cfgs[k]["representation_health"]["user_effective_rank"]["mean"] for k in order]
    unif = [cfgs[k]["representation_health"]["user_uniformity"]["mean"] for k in order]
    r5 = [cfgs[k]["overall"]["recall@5"]["mean"] * 100 for k in order]

    colors = ["#c0392b" if k == "no_stop_grad" else ("#1f4e79" if k == "full_model" else "#5c8ab8") for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    y = np.arange(len(order))
    bars = ax1.barh(y, ranks, color=colors)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("User Embedding Effective Rank (Higher = Less Collapse)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Spectral Effective Rank of User Catalog", fontsize=11.5, fontweight="bold")
    for bar, val in zip(bars, ranks):
        ax1.text(val + max(ranks) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=8.8, fontweight="bold")
    ax1.set_xlim(0, max(ranks) * 1.18)

    # Carefully stagger scatter annotations for closely clustered x-coordinates
    offsets = {
        "full_model": (7, 6),
        "no_uid_reg": (7, -11),
        "no_infonce": (7, 4),
        "no_bce": (7, -12),
        "no_prefix": (7, 3),
        "no_seq_uid": (7, 3),
        "no_stop_grad": (-85, 8),
    }
    for i, k in enumerate(order):
        ax2.scatter(
            unif[i],
            r5[i],
            s=130,
            color=colors[i],
            edgecolor="black",
            linewidth=0.8,
            zorder=4,
        )
        dx, dy = offsets.get(k, (6, 4))
        ax2.annotate(
            DISPLAY_NAMES.get(k, k),
            (unif[i], r5[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if k in ("full_model", "no_stop_grad") else "normal",
        )
    ax2.set_xlabel("Hyperspherical Uniformity (More Negative = Better Spread)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Test Overall Recall@5 (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Representation Spread vs. Cold-Start Retrieval Quality", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(min(unif) - 0.15, max(unif) + 0.35)
    ax2.set_ylim(min(r5) - 0.8, max(r5) + 0.9)

    fig.suptitle("Representation Geometry & Stop-Gradient Collapse Diagnostics", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


def plot_gpu_scaling(scale_data: Dict[str, Any], out_path: Path) -> None:
    """Two-panel Systems benchmark: multi-GPU DDP throughput scaling & 1M-user retrieval latency."""
    _apply_style()
    ddp = scale_data.get("ddp_benchmarks", [])
    ret = scale_data.get("retrieval_1m_benchmark", {}).get("benchmarks", [])
    gpu_name = scale_data.get("gpu_name", "GPU")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))

    if ddp:
        labels = [r["label"].replace("_", "\n") for r in ddp]
        tput = [r["global_user_positions_per_sec"] / 1000.0 for r in ddp]  # k user-steps / sec
        bar_colors = [
            "#7f8c8d" if r["precision"] == "fp32" else ("#1b9e77" if r["compiled"] else "#1f4e79")
            for r in ddp
        ]
        x = np.arange(len(ddp))
        bars = ax1.bar(x, tput, color=bar_colors)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.3)
        ax1.set_ylabel("Throughput (k user-positions / sec)", fontsize=10, fontweight="bold")
        m_params = ddp[0].get("total_params", 0) / 1e6
        ax1.set_title(f"A. {m_params:.0f}M-Param NUR Training Throughput ({gpu_name})", fontsize=11.0, fontweight="bold")
        for bar, r in zip(bars, ddp):
            h = bar.get_height()
            eff = r.get("scaling_efficiency_pct", 100.0)
            txt = f"{h:,.0f}k/s" if r["world_size"] == 1 else f"{h:,.0f}k/s\n({eff:.0f}% eff)"
            ax1.text(bar.get_x() + bar.get_width() / 2, h + max(tput) * 0.02, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax1.set_ylim(0, max(tput) * 1.24)

    if ret:
        bs = [str(r["batch_size"]) for r in ret]
        p50 = [r["e2e_p50_ms"] for r in ret]
        p99 = [r["e2e_p99_ms"] for r in ret]
        qps = [r["qps_items_per_sec"] / 1000.0 for r in ret]

        x2 = np.arange(len(bs))
        w = 0.34
        ax2.bar(x2 - w / 2, p50, w, label="E2E Latency P50 (ms)", color="#2b6cb0")
        ax2.bar(x2 + w / 2, p99, w, label="E2E Latency P99 (ms)", color="#dd6b20")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([f"B={b}" for b in bs], fontsize=9.5)
        ax2.set_ylabel("End-to-End Serving Latency (ms)", fontsize=10, fontweight="bold")
        ax2.set_title("B. 1M-User Exact Top-50 Cold-Start Retrieval Serving", fontsize=11.0, fontweight="bold")

        ax2_twin = ax2.twinx()
        ax2_twin.spines["top"].set_visible(False)
        ax2_twin.plot(x2, qps, color="#1b9e77", marker="o", linewidth=2.2, label="Serving QPS (k items/s)")
        ax2_twin.set_ylabel("Throughput (k cold-start items / sec)", fontsize=10, fontweight="bold", color="#1b9e77")
        ax2_twin.tick_params(axis="y", labelcolor="#1b9e77")

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

    fig.suptitle(f"High-Performance GPU Systems Benchmark ({gpu_name}, 1M User Catalog)", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


# Backward-compatible alias
plot_b200_scaling = plot_gpu_scaling


def plot_cross_gpu_comparison(
    a100_data: Dict[str, Any],
    h100_data: Dict[str, Any],
    out_path: Path,
) -> None:
    """Two-panel cross-generation benchmark: 8x A100-SXM4-80GB vs 8x H100 80GB HBM3."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # Panel A: DDP training throughput (items/sec) across configurations
    a100_map = {r["label"]: r for r in a100_data.get("ddp_benchmarks", [])}
    h100_map = {r["label"]: r for r in h100_data.get("ddp_benchmarks", [])}
    selected = [
        ("1gpu_fp32", "1×GPU\nFP32"),
        ("1gpu_bf16", "1×GPU\nBF16"),
        ("1gpu_bf16_compile", "1×GPU\nBF16+Comp"),
        ("2gpu_bf16_ddp", "2×GPU\nDDP"),
        ("4gpu_bf16_ddp", "4×GPU\nDDP"),
        ("8gpu_bf16_ddp", "8×GPU\nDDP"),
    ]
    labels = [disp for _, disp in selected]
    a_vals = [a100_map[k]["global_items_per_sec"] / 1000.0 for k, _ in selected]
    h_vals = [h100_map[k]["global_items_per_sec"] / 1000.0 for k, _ in selected]

    x = np.arange(len(selected))
    w = 0.36
    b_a = ax1.bar(x - w / 2, a_vals, w, label="NVIDIA A100-SXM4-80GB", color="#6c7a89")
    b_h = ax1.bar(x + w / 2, h_vals, w, label="NVIDIA H100 80GB HBM3", color="#1b9e77")

    for i, (ba, bh) in enumerate(zip(b_a, b_h)):
        va, vh = a_vals[i], h_vals[i]
        ratio = vh / va if va > 0 else 0.0
        ax1.text(ba.get_x() + ba.get_width() / 2, va + max(h_vals) * 0.015, f"{va:.1f}k", ha="center", va="bottom", fontsize=7.6, color="#4a5568")
        ax1.text(bh.get_x() + bh.get_width() / 2, vh + max(h_vals) * 0.015, f"{vh:.1f}k\n({ratio:.2f}×)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f6b4e")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Training Throughput (k items / sec)", fontsize=10, fontweight="bold")
    ax1.set_title("A. 390M-Param NUR Training Throughput: A100 vs H100", fontsize=11.2, fontweight="bold")
    ax1.set_ylim(0, max(h_vals) * 1.24)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.8)

    # Panel B: 1M-User Exact Top-50 Serving Latency P50 & QPS
    a_ret = a100_data.get("retrieval_1m_benchmark", {}).get("benchmarks", [])
    h_ret = h100_data.get("retrieval_1m_benchmark", {}).get("benchmarks", [])
    bs = [r["batch_size"] for r in h_ret]
    x2 = np.arange(len(bs))
    a_p50 = [r["e2e_p50_ms"] for r in a_ret]
    h_p50 = [r["e2e_p50_ms"] for r in h_ret]
    a_qps = [r["qps_items_per_sec"] / 1000.0 for r in a_ret]
    h_qps = [r["qps_items_per_sec"] / 1000.0 for r in h_ret]

    ba2 = ax2.bar(x2 - w / 2, a_p50, w, label="A100 E2E P50 (ms)", color="#a0aec0")
    bh2 = ax2.bar(x2 + w / 2, h_p50, w, label="H100 E2E P50 (ms)", color="#2b6cb0")
    for ba, bh, va, vh in zip(ba2, bh2, a_p50, h_p50):
        ax2.text(ba.get_x() + ba.get_width() / 2, va + 0.5, f"{va:.1f}", ha="center", va="bottom", fontsize=7.5, color="#4a5568")
        ax2.text(bh.get_x() + bh.get_width() / 2, vh + 0.5, f"{vh:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1a365d")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"B={b}" for b in bs], fontsize=9.2)
    ax2.set_ylabel("End-to-End Serving Latency P50 (ms)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(a_p50) * 1.25)
    ax2.set_title("B. 1M-User Exact Top-50 Serving Latency & QPS", fontsize=11.2, fontweight="bold")

    ax2_t = ax2.twinx()
    ax2_t.spines["top"].set_visible(False)
    ax2_t.plot(x2, a_qps, color="#718096", marker="s", linestyle="--", linewidth=1.8, label="A100 QPS (k items/s)")
    ax2_t.plot(x2, h_qps, color="#d95f02", marker="o", linewidth=2.3, label="H100 QPS (k items/s)")
    ax2_t.set_ylabel("Serving QPS (k cold-start items / sec)", fontsize=10, fontweight="bold", color="#d95f02")
    ax2_t.tick_params(axis="y", labelcolor="#d95f02")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle("Cross-Generation GPU Systems Scaling: 8×NVIDIA A100-SXM4-80GB vs 8×NVIDIA H100 80GB HBM3", fontsize=12.8, fontweight="bold", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_figures(
    ablation_summary: Dict[str, Any],
    scaling_data: Dict[str, Any] | None,
    fig_dir: Path,
    a100_scaling_data: Dict[str, Any] | None = None,
) -> List[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    p1 = fig_dir / "01_ablation_recall5.png"
    plot_ablation_buckets(ablation_summary, p1)
    created.append(p1)

    p2 = fig_dir / "02_coldstart_trajectory.png"
    plot_coldstart_trajectory(ablation_summary, p2)
    created.append(p2)

    p3 = fig_dir / "03_stop_grad_collapse.png"
    plot_representation_health(ablation_summary, p3)
    created.append(p3)

    if scaling_data:
        p4 = fig_dir / "04_h100_ddp_and_retrieval.png"
        plot_gpu_scaling(scaling_data, p4)
        created.append(p4)

    if scaling_data and a100_scaling_data:
        p5 = fig_dir / "05_a100_vs_h100_scaling.png"
        plot_cross_gpu_comparison(a100_scaling_data, scaling_data, p5)
        created.append(p5)

    return created
