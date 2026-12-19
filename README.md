# Next-User Retrieval (NUR): Generative Content Cold-Start Recommendation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-14%2F14%20passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end PyTorch research & high-performance GPU systems implementation of **Next-User Retrieval (NUR)**—an **item-centric generative retrieval paradigm** for **Content Cold-Start** in short-video and short-drama feeds (e.g., Douyin / TikTok / Short-Drama IAA feeds).

Instead of classical user-to-item two-tower matching—which struggles when newly uploaded content has zero interaction history and non-stationary audience expansion—NUR **inverts the retrieval direction**:

> Given a cold-start item's observable **Content Prefix** $P_i$ and the chronological sequence of users who have positively engaged with it so far $U_{i,<t} = (u_0, \dots, u_{t-1})$, a **Content-Prefix Transformer Encoder + Causal Sequential-UID Decoder** autoregressively predicts the normalized vector $\hat{v}_{i,t} \in \mathbb{S}^{d-1}$ of the **next user** $u_t$ likely to engage—enabling seamless zero-interaction recall ($t=0$) and online audience circle expansion ($t \ge 1$).

---

## Key Highlights (Measured on 8×H100 80GB HBM3 & 8×A100-SXM4-80GB)

| Dimension | Verified Result |
| :--- | :--- |
| **Zero-Interaction Cold Start (`t = 0`)** | **46.13% Recall@5** on unseen test items on H100 (**47.34%** on A100); removing the Content Prefix Encoder (`no_prefix`) collapses `t=0` Recall@5 to **0.33% / 0.22%**. |
| **Dynamic Audience Diffusion (`t ≥ 4`)** | **18.79% Recall@5** on warm audience expansion; removing causal historical UID decoding (`no_seq_uid`) drops warm diffusion to **11.46%** (**−7.33 pts**). |
| **Collapse Prevention (`Stop-Gradient`)** | Removing `stop_grad` on target user embeddings (`no_stop_grad`) causes measurable representation collapse: **User Effective Rank drops 42.93 → 35.96**, **Uniformity degrades −3.51 → −2.06**, and Overall Recall@5 falls **−0.77 pts**. |
| **Cross-Hardware Reproducibility** | Full **7-config × 3-seed (21 runs)** ablation reproduces identically across **8×H100 80GB HBM3** (`348.7s` wall time) and **8×A100-SXM4-80GB** (`636.4s` wall time). |
| **390M-Param Multi-GPU DDP Scaling** | **60,377 items/s** (**1.93M user-positions/s**, **90.12% scaling efficiency**, **21.9× vs 1×FP32**) on **8×H100 BF16 DDP** (**1.78× faster** than 8×A100's 34,002 items/s); **`torch.compile`** reaches **51.17 ms median step** (**~80k items/s steady-state**). |
| **1M-User Exact Top-50 Serving** | **6.65 ms E2E P50** (`0.30 ms` GPU Top-50 scan @ `1,718 GB/s` HBM3 BW) at `B=1`, scaling to **62,748 cold-start items/s** at `B=1024` on **H100** (**2.03× faster** than A100). |
| **Correctness Verification** | **14 / 14 automated unit tests** verifying zero future-token output & gradient leakage, stop-gradient target detachment, ablation invariances, and strictly disjoint cold-start item splits. |

---

## Architecture & Multi-Task Objective

See [`docs/01_architecture_and_math.md`](docs/01_architecture_and_math.md) for the complete mathematical derivation.

```text
  Observable Content Metadata                   Positive Feedback User Sequence
  [Cat, SubCat, Tags, Creator, Dur, Dense]      [BOS,  u_0,  u_1, ..., u_{L-2}]
                 │                                             │
        ContentPrefixEncoder                         UserRepresentationTower
          (K=6 prefix tokens)                    (Sequential UID + Profile Proj)
                 │                                             │
     Transformer Encoder (Pre-LN)                   + Step Positional Embedding
                 │                                             │
          Content Memory M ──────────── Cross-Attn ──▶ Causal Transformer Decoder
             [B, 6, d]                                (Strict Upper-Tri Mask)
                                                               │
                                                   Dynamic Audience State h_t
                                                           [B, L, d]
                                                      ┌────────┴────────┐
                                                      ▼                 ▼
                                            Next-User Vector Head   Exposure BCE Head
                                             v_hat_t ∈ S^{d-1}       s(h_t, e_u)
                                              │          │                │
                                          InfoNCE     UID Reg        Exposure BCE
                                        (w/ sg(e_u)) (w/ sg(e_u))   (Pos vs Hard Neg)
```

$$\mathcal{L}_{\text{total}} = \lambda_{\text{nce}} \mathcal{L}_{\text{InfoNCE}} + \lambda_{\text{bce}} \mathcal{L}_{\text{BCE}} + \lambda_{\text{reg}} \mathcal{L}_{\text{UID-Reg}}$$

- **$\mathcal{L}_{\text{InfoNCE}}$**: Global contrastive retrieval with in-batch & cross-GPU `all_gather` negatives and same-UID false-negative masking.
- **$\mathcal{L}_{\text{BCE}}$**: Local discriminative scoring against **exposed non-interacting semi-hard negative users** (modeling coarse-retrieval impressions that did not convert).
- **$\mathcal{L}_{\text{UID-Reg}}$**: Position-wise SmoothL1 + Cosine vector alignment to $\text{sg}(e_{u_{i,t}})$ with **Stop-Gradient** to eliminate target co-adaptation collapse.

---

## Track A: Controlled Cold-Start Ablation & Collapse Diagnostics

Evaluated on **4,000 strictly unseen cold-start test items** (zero item overlap with train/val; 2,048-user full-catalog exact retrieval; 12 chronological interaction steps per item; **7 configurations × 3 random seeds = 21 full training runs**). Each test item contains unobserved implicit nuances (`nuance_vec`, analogous to hook/pacing quality in short-drama feeds) and non-stationary audience diffusion (`drift_vec`).

### 1. Full 7-Configuration Ablation Table (Measured on 8×H100 80GB HBM3, Mean ± Std over 3 Seeds)

*Bayes-Optimal Oracle Ceiling on Test: Overall Recall@5 = **67.83%**, Zero-Interaction (`t=0`) = **63.10%**, Existing-Interaction (`t≥1`) = **68.26%**.*

| Configuration | Overall R@5 (%) | Overall R@10 (%) | NDCG@10 (%) | MRR (%) | Zero-Inter `t=0` R@5 (%) | Early Warm `t=1..3` R@5 (%) | Warm Diff `t≥4` R@5 (%) | User Eff. Rank ↑ | Uniformity ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full_model`** | **24.30 ± 0.18** | **39.45** | **20.31** | **16.89** | **46.13** | **31.73** | 18.79 | **42.93** | **−3.51** |
| `no_uid_reg` | 24.18 ± 0.24 | 39.27 | 20.15 | 16.76 | 45.63 | 31.28 | 18.84 | 42.93 | −3.51 |
| `no_infonce` | 23.94 ± 0.11 | 39.01 | 20.10 | 16.78 | 45.72 | 31.19 | 18.50 | 42.93 | −3.51 |
| `no_bce` | 23.59 ± 0.14 | 38.52 | 19.77 | 16.50 | 45.56 | 30.94 | 18.08 | 42.93 | −3.51 |
| `no_stop_grad` | 23.53 ± 0.14 | 38.75 | 19.77 | 16.43 | 45.26 | 31.06 | 17.99 | **35.96** *(collapse)* | **−2.06** |
| `no_prefix` | 20.61 ± 0.11 | 34.09 | 17.33 | 14.51 | **0.33** *(collapse)* | 28.87 | 20.05 | 42.93 | −3.51 |
| `no_seq_uid` | 18.41 ± 0.24 | 30.94 | 15.57 | 13.25 | 45.02 | 28.06 | **11.46** *(collapse)* | 42.93 | −3.51 |

> **Cross-Hardware Verification (`8×A100-SXM4-80GB`)**: Every directional finding reproduces cleanly on A100 (`results/a100_ablation_summary.json`): `full_model` = **24.40 ± 0.14%**, `no_prefix` `t=0` = **0.22%**, `no_seq_uid` `t≥4` = **11.39%**, `no_stop_grad` User Eff.Rank = **35.11** (Uniformity **−2.07**).

### 2. Cold-Start Bucket Breakdown & Step-by-Step Audience Evolution

<p align="center">
  <img src="results/figures/01_ablation_recall5.png" alt="7-Config Ablation and Cold-Start Buckets" width="96%"/>
</p>

<p align="center">
  <img src="results/figures/02_coldstart_trajectory.png" alt="Dynamic Audience Evolution Trajectory" width="92%"/>
</p>

### 3. Stop-Gradient Representation Collapse Diagnostics

<p align="center">
  <img src="results/figures/03_stop_grad_collapse.png" alt="Stop-Gradient Representation Collapse Diagnostics" width="96%"/>
</p>

---

## Track B: Multi-GPU DDP Scaling & 1M-User Serving Benchmark

Benchmarking a production-scale **390.4M-parameter NUR Transformer** (`6E + 6D`, `d_model = 768`, `L = 32`, **1,000,000-user catalog**, `per_gpu_batch = 512`, cross-GPU `all_gather` InfoNCE negatives) across both **8×NVIDIA H100 80GB HBM3** and **8×NVIDIA A100-SXM4-80GB**.

### 1. Multi-GPU Training Throughput Scaling (`results/h100_scaling_benchmark.json` vs `results/a100_scaling_benchmark.json`)

| Config | Global Batch | H100 Items/s | H100 User-Steps/s | H100 Step P50 / P95 (ms) | H100 Scaling Eff. | A100 Items/s | H100 / A100 Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1gpu_fp32` | 512 | 2,751.9 | 88,061 | 186.0 / 186.3 | — | 1,173.1 | **2.35×** |
| `1gpu_bf16` | 512 | 8,374.5 | 267,985 | 61.1 / 61.4 | 100.0% | 4,654.4 | **1.80×** |
| `1gpu_bf16_compile` | 512 | 11,473.0 | 367,136 | 44.6 / 44.9 | **137.0%** *(+37% vs eager)* | 6,160.7 | **1.86×** |
| `2gpu_bf16_ddp` | 1,024 | 15,474.2 | 495,175 | 65.4 / 69.4 | **92.39%** | 8,833.8 | **1.75×** |
| `4gpu_bf16_ddp` | 2,048 | 31,157.3 | 997,033 | 65.4 / 68.5 | **93.01%** | 17,405.4 | **1.79×** |
| `8gpu_bf16_ddp` | 4,096 | **60,376.6** | **1,932,052** | **66.9 / 69.7** | **90.12%** (**21.9× vs FP32**) | 34,002.4 | **1.78×** |
| `8gpu_bf16_ddp_compile`\* | 4,096 | 56,157.6 *(mean)* / **~80,047** *(P50)* | 1,797,044 *(mean)* / **~2.56M** *(P50)* | **51.2 / 52.1** | — | 29,512.9 *(mean)* | **1.90×** |

*\*Note on `8gpu_bf16_ddp_compile`: Steady-state step latency drops to **51.17 ms P50 / 52.13 ms P95** (~80.0k items/s, **1.33× faster** than eager 8×H100 DDP) with peak VRAM **10.42 GB/GPU**; the reported mean (72.94 ms) includes one-time Inductor/Triton compilation warmup on the initial timed step.*

### 2. Production 1,000,000-User Exact Top-50 Retrieval Serving (FP16 GPU Index, 488.3 MB)

| Batch Size (`B`) | H100 E2E P50 (ms) | H100 E2E P99 (ms) | H100 ANN+Top50 P50 (ms) | H100 QPS (items/s) | H100 Eff. HBM3 BW | A100 E2E P50 (ms) | A100 QPS (items/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **6.65** | 8.15 | **0.30** | 150.5 | **1,717.7 GB/s** | 14.95 | 66.9 |
| **16** | **7.43** | 8.04 | 0.41 | 2,152.5 | 1,413.3 GB/s | 16.70 | 957.8 |
| **64** | **7.82** | 8.17 | 0.82 | 8,186.0 | 931.7 GB/s | 17.33 | 3,692.4 |
| **256** | **9.33** | 9.69 | 2.33 | 27,441.2 | 659.5 GB/s | 20.04 | 12,772.1 |
| **1024** | **16.32** | 16.43 | 8.46 | **62,747.7** | 544.6 GB/s | 33.13 | 30,912.4 |

<p align="center">
  <img src="results/figures/04_h100_ddp_and_retrieval.png" alt="8xH100 DDP Scaling and 1M-User Retrieval Serving" width="96%"/>
</p>

<p align="center">
  <img src="results/figures/05_a100_vs_h100_scaling.svg" alt="Cross-Generation GPU Scaling: 8xA100 vs 8xH100" width="96%"/>
</p>

---

## Repository Structure

```text
next-user-retrieval/
├── configs/
│   ├── ablation_matrix.yaml         # 7-config × 3-seed controlled cold-start ablation
│   └── scale_8gpu_b200.yaml         # 390M-param 1M-user DDP & serving benchmark config
├── docs/
│   └── 01_architecture_and_math.md  # Full architecture & mathematical formulation
├── results/
│   ├── ablation_summary.json        # 8×H100 7×3 ablation summary (all metrics + CI)
│   ├── ablation_runs.json           # Per-seed raw run records (21 runs)
│   ├── h100_scaling_benchmark.json  # 8×H100 DDP & 1M-user serving measurements
│   ├── a100_ablation_summary.json   # 8×A100 cross-hardware ablation verification
│   ├── a100_scaling_benchmark.json  # 8×A100 DDP & 1M-user serving measurements
│   └── figures/                     # Publication-grade figures (01–05)
├── scripts/
│   ├── run_ablation_suite.py        # Multi-GPU parallel 7×3 ablation runner
│   ├── run_ddp_scale_benchmark.py   # PyTorch DDP + all_gather InfoNCE + 1M serving bench
│   ├── run_b200_scale_suite.sh      # End-to-end 1/2/4/8-GPU scaling orchestrator
│   └── generate_report_assets.py    # Reproducible figure generator
├── src/nur/
│   ├── data/synthetic.py            # Cold-start & dynamic audience diffusion simulator
│   ├── models/                      # ContentPrefixEncoder + Causal Decoder + User Tower
│   ├── losses/joint_loss.py         # InfoNCE + Exposure BCE + Stop-Grad UID Regression
│   ├── metrics/retrieval.py         # Exact Recall@K, NDCG@K, MRR, Effective Rank, Uniformity
│   ├── engine/trainer.py            # BF16/FP32 training & evaluation loop
│   └── plotting/figures.py          # Matplotlib visualization suite
└── tests/                           # 14 automated correctness & leakage-prevention tests
```

---

## Quickstart

### 1. Install
```bash
pip install -e ".[dev]"
```

### 2. Run Correctness & Causal-Leakage Verification Tests (14 tests)
```bash
pytest -v
```
Tests verify:
- **Zero future-token output leakage** (`test_causal_mask_zero_future_output_leakage`)
- **Zero future-token gradient leakage** (`test_causal_mask_zero_future_gradient_leakage`)
- **Negative control**: disabling the causal mask *does* leak future tokens
- **Stop-gradient detachment** on target user projections (`test_stop_gradient_blocks_target_projection_grad`)
- **All 7 ablation configs** forward/backward pass + `no_prefix` / `no_seq_uid` strict invariances
- **Strictly disjoint train/val/test cold-start item splits**

### 3. Reproduce Track A (7-Config × 3-Seed Ablation Suite)
```bash
python3 scripts/run_ablation_suite.py --config configs/ablation_matrix.yaml --out-dir results
```

### 4. Reproduce Track B (Multi-GPU DDP Scaling & 1M-User Retrieval Serving)
```bash
bash scripts/run_b200_scale_suite.sh results configs/scale_8gpu_b200.yaml
```

### 5. Regenerate Figures
```bash
python3 scripts/generate_report_assets.py --results-dir results
```

---

## Roadmap

- [x] **Track A**: Controlled cold-start & audience diffusion benchmark (7-config × 3-seed ablation, Bayes-optimal oracle, collapse diagnostics, 14/14 unit tests)
- [x] **Track B**: 390M-param multi-GPU DDP scaling & 1M-user exact Top-50 serving benchmark across **8×A100-SXM4-80GB** and **8×H100 80GB HBM3**
- [ ] **Track C (In Progress)**: Real short-video feed validation on **KuaiRand** (inverting impression + watch-time logs into chronological item-centric user sequences with real exposed non-clicked negatives, benchmarked against Two-Tower, Content-Only, and ItemCF baselines)

---

## License

MIT License. See [`LICENSE`](LICENSE) for details.
