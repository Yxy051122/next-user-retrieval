# Next-User Retrieval (NUR): Generative Content Cold-Start Recommendation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-14%2F14%20passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end PyTorch research & high-performance GPU systems implementation of **Next-User Retrieval (NUR)**—an **item-centric generative retrieval paradigm** for **Content Cold-Start** in short-video and short-drama feeds (e.g., Douyin / TikTok / Short-Drama IAA feeds).

Instead of classical user-to-item two-tower matching—which struggles when newly uploaded content has zero interaction history and non-stationary audience expansion—NUR **inverts the retrieval direction**:

> Given a cold-start item's observable **Content Prefix** $P_i$ and the chronological sequence of users who have positively engaged with it so far $U_{i,<t} = (u_0, \dots, u_{t-1})$, a **Content-Prefix Transformer Encoder + Causal Sequential-UID Decoder** autoregressively predicts the normalized vector $\hat{v}_{i,t} \in \mathbb{S}^{d-1}$ of the **next user** $u_t$ likely to engage—enabling seamless zero-interaction recall ($t=0$) and online audience circle expansion ($t \ge 1$).

---

## Key Highlights (Verified Across 4 NVIDIA Flagship GPU Generations: 8×A100 / 8×H100 / 8×H200 / 8×B200)

| Dimension | Verified Result |
| :--- | :--- |
| **Zero-Interaction Cold Start (`t = 0`)** | **46.13–47.34% Recall@5** on strictly unseen test items across all 4 clusters; removing the Content Prefix Encoder (`no_prefix`) collapses `t=0` Recall@5 to **0.18–0.33%**. |
| **Dynamic Audience Diffusion (`t ≥ 4`)** | **18.79% Recall@5** on warm audience expansion; removing causal historical UID decoding (`no_seq_uid`) drops warm diffusion to **11.29–11.46%** (**−7.3 pts**). |
| **Collapse Prevention (`Stop-Gradient`)** | Removing `stop_grad` on target user embeddings (`no_stop_grad`) causes measurable representation collapse: **User Effective Rank drops 42.93 → 35.10–35.96**, **Uniformity degrades −3.51 → −2.06**, and Overall Recall@5 falls **−0.7 to −0.8 pts**. |
| **4-Generation Cross-Hardware Reproducibility** | Full **7-config × 3-seed (21 runs)** ablation reproduces cleanly across **8×A100**, **8×H100**, **8×H200**, and **8×B200** (`346.7s` wall time on 8×B200 vs `636.4s` on 8×A100). |
| **390M-Param Multi-GPU DDP Scaling** | Scales from **34,002 items/s** on 8×A100 → **60,377** on 8×H100 → **74,183** eager / **93,267 compiled (`2.98M user-steps/s`)** on 8×H200 → **77,363 eager / ~102,298 steady-state compiled (`3.27M user-steps/s`, `40.04 ms P50`)** on **8×B200**. Single-GPU `torch.compile` on B200 achieves **17,232 items/s (+52.3% over eager, 2.80× vs A100)**. |
| **1M-User Exact Top-50 Serving** | **6.61 ms E2E P50** (`0.24 ms` GPU Top-50 scan @ **`2,133 GB/s`** HBM3e BW) at `B=1` on **H200**, and **67,849 cold-start items/s** (`15.09 ms P50 / 15.18 ms P99`) at `B=1024` on **B200** (**2.19× faster** than A100). |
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

> **4-Cluster Reproducibility**: Identical directional findings verified independently on **8×A100** (`results/a100_ablation_summary.json`: Full `24.40%`, `no_prefix t=0` `0.22%`, `no_stop_grad` Eff.Rank `35.11`), **8×H200** (`results/h200_ablation_summary.json`: Full `24.31%`, `no_prefix t=0` `0.29%`, `no_stop_grad` Eff.Rank `35.10`), and **8×B200** (`results/b200_ablation_summary.json`: Full `23.89%`, `no_prefix t=0` `0.18%`, `no_stop_grad` Eff.Rank `35.68`).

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

## Track B: Four-Generation Multi-GPU DDP Scaling & 1M-User Serving Benchmark

Benchmarking a production-scale **390.4M-parameter NUR Transformer** (`6E + 6D`, `d_model = 768`, `L = 32`, **1,000,000-user catalog**, `per_gpu_batch = 512`, cross-GPU `all_gather` InfoNCE negatives) across **8×A100-SXM4-80GB**, **8×H100 80GB HBM3**, **8×H200 141GB HBM3e**, and **8×B200 180GB Blackwell**.

### 1. Multi-GPU Training Throughput Across 4 GPU Generations (Items/sec)

| Config (Global Batch) | 8×A100-SXM4 80G | 8×H100 80G HBM3 | 8×H200 141G HBM3e | 8×B200 180G Blackwell | Best vs A100 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1gpu_fp32` (512) | 1,173.1 | 2,751.9 | 2,843.7 | **3,344.4** | **2.85×** |
| `1gpu_bf16` (512) | 4,654.4 | 8,374.5 | 10,332.7 | **11,317.1** | **2.43×** |
| `1gpu_bf16_compile` (512) | 6,160.7 | 11,473.0 | 14,008.5 | **17,232.3** *(+52.3% compile)* | **2.80×** |
| `2gpu_bf16_ddp` (1,024) | 8,833.8 *(94.9%)* | 15,474.2 *(92.4%)* | 19,211.8 *(93.0%)* | **20,975.5** *(92.7%)* | **2.37×** |
| `4gpu_bf16_ddp` (2,048) | 17,405.4 *(93.5%)* | 31,157.3 *(93.0%)* | 38,204.2 *(92.4%)* | **42,303.9** *(93.5%)* | **2.43×** |
| `8gpu_bf16_ddp` (4,096) | 34,002.4 *(91.3%)* | 60,376.6 *(90.1%)* | 74,183.2 *(89.7%)* | **77,363.4** *(2.48M steps/s)* | **2.28×** |
| `8gpu_bf16_ddp_compile`\* (4,096) | 43,542 *(P50: 94.1ms)* | 80,047 *(P50: 51.2ms)* | **93,267 mean / 97,780 P50** *(41.9ms)* | **~102,298 P50** *(40.0ms, 3.27M steps/s)* | **2.35×** |

*\*Note on `8gpu_bf16_ddp_compile`: Steady-state throughput is computed from median step latency `P50` (`global_batch / p50_sec`) because PyTorch Inductor's one-time JIT graph compilation occurs inside the first timed step on H100/B200/A100 (`results/*_scaling_benchmark.json` preserves exact mean, P50, and P95 step timings). On H200, full timed mean reaches **93,267.1 items/s (2.98M user-steps/s, 112.8% vs eager 8×BF16)**.*

### 2. Production 1,000,000-User Exact Top-50 Retrieval Serving (FP16 GPU Index, 488.3 MB)

| Batch Size | A100 P50 (ms) / QPS | H100 P50 (ms) / QPS | H200 P50 (ms) / QPS | B200 P50 (ms) / QPS | Best Speedup vs A100 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **B = 1** | 14.95 ms / 66.9 | 6.65 ms / 150.5 | **6.61 ms / 151.3** *(ANN 0.24ms, 2,133 GB/s)* | 7.09 ms / 141.1 *(P99 7.16ms)* | **2.26×** |
| **B = 16** | 16.70 ms / 957.8 | 7.43 ms / 2,152.5 | **7.11 ms / 2,249.3** | 7.75 ms / 2,065.4 *(ANN 0.30ms, 1,909 GB/s)* | **2.35×** |
| **B = 64** | 17.33 ms / 3,692.4 | 7.82 ms / 8,186.0 | **7.50 ms / 8,537.4** | 8.17 ms / 7,831.0 *(ANN 0.70ms)* | **2.31×** |
| **B = 256** | 20.04 ms / 12,772.1 | 9.33 ms / 27,441.2 | **9.03 ms / 28,347.5** | 9.64 ms / 26,554.6 *(ANN 2.06ms)* | **2.22×** |
| **B = 1024** | 33.13 ms / 30,912.4 | 16.32 ms / 62,747.7 | 15.91 ms / 64,359.5 | **15.09 ms / 67,849.0** *(P99 15.18ms)* | **2.19×** |

<p align="center">
  <img src="results/figures/05_4gen_gpu_scaling.svg" alt="Four-Generation NVIDIA GPU Scaling: A100 vs H100 vs H200 vs B200" width="98%"/>
</p>

<p align="center">
  <img src="results/figures/04_b200_ddp_and_retrieval.png" alt="8xB200 DDP Scaling and 1M-User Retrieval Serving" width="96%"/>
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
│   ├── a100_{ablation_summary,scaling_benchmark}.json
│   ├── h100_scaling_benchmark.json
│   ├── h200_{ablation_summary,scaling_benchmark}.json
│   ├── b200_{ablation_summary,scaling_benchmark}.json
│   └── figures/                     # Publication-grade figures (01–05 across 4 GPU gens)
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
- [x] **Track B**: 390M-param multi-GPU DDP scaling & 1M-user exact Top-50 serving benchmark across **4 NVIDIA flagship generations** (**8×A100**, **8×H100**, **8×H200**, **8×B200**)
- [ ] **Track C (In Progress)**: Real short-video feed validation on **KuaiRand-Pure** (inverting real impression + watch-time logs into chronological item-centric user sequences with real exposed non-clicked negatives, benchmarked against Popularity, Content-Only, Two-Tower Warmup, and ItemCF)
- [ ] **Track D (In Progress)**: Value-weighted multi-objective NUR (shallow click vs deep completion / long-view high-value users for short-drama IAA feeds) + `O(1)` incremental KV-Cache online serving

---

## License

MIT License. See [`LICENSE`](LICENSE) for details.
