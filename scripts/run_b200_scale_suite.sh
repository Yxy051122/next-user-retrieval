#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-results}"
CONFIG="${2:-configs/scale_8gpu_b200.yaml}"
TMP_SCALE="${OUT_DIR}/scale_raw"
mkdir -p "${TMP_SCALE}"

NUM_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "=== High-Scale Multi-GPU DDP & 1M-User Retrieval Suite (${NUM_GPUS} GPUs detected) ==="

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export NCCL_DEBUG=WARN
# Single-node NVLink P2P hardening: disable external OFI/FasTrak net/tuner plugins
# (prevents NCCL 2.30+ ABI/plugin crashes on GCP H100 a3-megagpu & AWS p5/p6 while preserving NVLink P2P)
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_NET_PLUGIN=none
export NCCL_NET=Socket
export NCCL_TUNER_PLUGIN=none
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# 1. Precision & compile comparison on 1 GPU
python3 scripts/run_ddp_scale_benchmark.py --config "${CONFIG}" --mode ddp --precision fp32 --label "1gpu_fp32" --out-file "${TMP_SCALE}/1gpu_fp32.json"
python3 scripts/run_ddp_scale_benchmark.py --config "${CONFIG}" --mode ddp --precision bf16 --label "1gpu_bf16" --out-file "${TMP_SCALE}/1gpu_bf16.json"
python3 scripts/run_ddp_scale_benchmark.py --config "${CONFIG}" --mode ddp --precision bf16 --compile --label "1gpu_bf16_compile" --out-file "${TMP_SCALE}/1gpu_bf16_compile.json"

# 2. Multi-GPU DDP scaling (2, 4, 8 GPUs with cross-GPU all-gather InfoNCE)
for NGPU in 2 4 8; do
  if [ "${NUM_GPUS}" -ge "${NGPU}" ]; then
    torchrun --standalone --nproc_per_node="${NGPU}" \
      scripts/run_ddp_scale_benchmark.py \
      --config "${CONFIG}" --mode ddp --precision bf16 \
      --label "${NGPU}gpu_bf16_ddp" \
      --out-file "${TMP_SCALE}/${NGPU}gpu_bf16_ddp.json"
  fi
done

MAX_COMP_GPU=0
if [ "${NUM_GPUS}" -ge 8 ]; then
  MAX_COMP_GPU=8
elif [ "${NUM_GPUS}" -ge 4 ]; then
  MAX_COMP_GPU=4
fi
if [ "${MAX_COMP_GPU}" -ge 4 ]; then
  torchrun --standalone --nproc_per_node="${MAX_COMP_GPU}" \
    scripts/run_ddp_scale_benchmark.py \
    --config "${CONFIG}" --mode ddp --precision bf16 --compile \
    --label "${MAX_COMP_GPU}gpu_bf16_ddp_compile" \
    --out-file "${TMP_SCALE}/${MAX_COMP_GPU}gpu_bf16_ddp_compile.json"
fi

# 3. 1,000,000-User Exact GPU Retrieval Serving Latency Benchmark
python3 scripts/run_ddp_scale_benchmark.py --config "${CONFIG}" --mode retrieval --out-file "${TMP_SCALE}/retrieval_1m.json"

# 4. Aggregate into unified results/b200_scaling_benchmark.json
python3 - "${TMP_SCALE}" "${OUT_DIR}/b200_scaling_benchmark.json" <<'PY'
import json
import sys
from pathlib import Path

raw_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])

order = [
    "1gpu_fp32",
    "1gpu_bf16",
    "1gpu_bf16_compile",
    "2gpu_bf16_ddp",
    "4gpu_bf16_ddp",
    "4gpu_bf16_ddp_compile",
    "8gpu_bf16_ddp",
    "8gpu_bf16_ddp_compile",
]

ddp_runs = []
for name in order:
    p = raw_dir / f"{name}.json"
    if p.exists():
        ddp_runs.append(json.loads(p.read_text()))

# Compute speedups & DDP scaling efficiency relative to 1gpu_bf16
base_bf16 = next((r for r in ddp_runs if r["label"] == "1gpu_bf16"), None)
base_fp32 = next((r for r in ddp_runs if r["label"] == "1gpu_fp32"), None)
for r in ddp_runs:
    if base_bf16:
        speedup_vs_1bf16 = r["global_items_per_sec"] / base_bf16["global_items_per_sec"]
        r["speedup_vs_1gpu_bf16"] = round(speedup_vs_1bf16, 3)
        r["scaling_efficiency_pct"] = round(100.0 * speedup_vs_1bf16 / r["world_size"], 2)
    if base_fp32:
        r["speedup_vs_1gpu_fp32"] = round(r["global_items_per_sec"] / base_fp32["global_items_per_sec"], 3)

retrieval = json.loads((raw_dir / "retrieval_1m.json").read_text()) if (raw_dir / "retrieval_1m.json").exists() else {}

merged = {
    "gpu_name": ddp_runs[0]["gpu_name"] if ddp_runs else "Unknown",
    "ddp_benchmarks": ddp_runs,
    "retrieval_1m_benchmark": retrieval,
}
out_path.write_text(json.dumps(merged, indent=2))
print(f"Saved aggregated scaling benchmark -> {out_path}")
PY
