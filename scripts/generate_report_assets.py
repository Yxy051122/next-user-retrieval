#!/usr/bin/env python3
"""Generate publication-quality figures from measured ablation & scaling JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nur.plotting.figures import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    ablation_path = res_dir / "ablation_summary.json"
    h100_scale_path = res_dir / "h100_scaling_benchmark.json"
    legacy_scale_path = res_dir / "b200_scaling_benchmark.json"
    a100_scale_path = res_dir / "a100_scaling_benchmark.json"

    ablation_summary = json.loads(ablation_path.read_text())
    if h100_scale_path.exists():
        scaling_data = json.loads(h100_scale_path.read_text())
    elif legacy_scale_path.exists():
        scaling_data = json.loads(legacy_scale_path.read_text())
    else:
        scaling_data = None
    a100_scaling_data = json.loads(a100_scale_path.read_text()) if a100_scale_path.exists() else None

    created = generate_all_figures(
        ablation_summary=ablation_summary,
        scaling_data=scaling_data,
        fig_dir=res_dir / "figures",
        a100_scaling_data=a100_scaling_data,
    )
    for p in created:
        print(f"Generated figure: {p}")


if __name__ == "__main__":
    main()
