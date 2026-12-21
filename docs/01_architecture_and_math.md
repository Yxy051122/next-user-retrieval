# Architecture & Mathematical Formulation: Next-User Retrieval (NUR)

## 1. Paradigm Shift: Content Cold-Start as Next-User Vector Prediction

Classical two-tower retrieval models learn an item embedding table $E_I(i)$ and a user embedding table $E_U(u)$ to predict which **item** a user will click next. While effective for mature items with thousands of impressions, this paradigm breaks down under **Content Cold Start**:

1. **Zero-Interaction Regime ($t = 0$)**: A newly uploaded short video has **zero interaction history**—its item ID embedding is untrained noise.
2. **Dynamic Audience Evolution ($t \ge 1$)**: As initial impressions convert, a video's target audience is **non-stationary**. Early positive engagements reveal unobserved content nuances (pacing, hook, humor, visual style) and drive **audience circle expansion (diffusion)** from niche early adopters into adjacent mainstream interest communities.

Inspired by Douyin's **Next-User Retrieval (NUR)** paradigm, we invert the generative modeling direction:

> **Given a cold-start item's observable Content Prefix $P_i$ and the chronological sequence of users who have positively engaged with it so far $U_{i, <t} = (u_0, u_1, \dots, u_{t-1})$, autoregressively predict the vector representation $\hat{v}_{i,t} \in \mathbb{S}^{d-1}$ of the *next* user $u_t$ who will positively interact with item $i$.**

Because *users* already have rich warm profiles on the platform while *items* are newly uploaded, framing cold-start recall in **user vector space** enables seamless zero-shot retrieval at $t = 0$ and continuous, online audience refinement at every subsequent positive feedback event $t = 1, 2, \dots, L-1$.

---

## 2. Model Architecture (`NURTransformer`)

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

### 2.1 Content Prefix Encoder (`ContentPrefixEncoder`)
Each cold-start item $i$ is tokenized into $K = 6$ structured prefix tokens:
- `category_tok` ($e_{\text{cat}}$), `subcategory_tok` ($e_{\text{sub}}$), mean-pooled multi-hot `tags_tok` ($\frac{1}{T}\sum_j e_{\text{tag}_j}$), `creator_tok`, `duration_tok`, and a 2-layer GELU MLP projection of dense multimodal video/audio/OCR features `content_dense_tok`.
- Adding learnable slot positional embeddings and passing through a Pre-LN Transformer Encoder produces content-audience memory $M_i \in \mathbb{R}^{K \times d}$.
- In the `no_prefix` ablation, all 6 prefix tokens are replaced with a constant learned `[MASK_PREFIX]` tensor, rigorously isolating the contribution of content attributes.

### 2.2 Causal Sequential UID Decoder
At decoding position $t \in \{0, \dots, L-1\}$:
- Position $t = 0$ consumes the learned `[BOS]` token and cross-attends **exclusively** to content memory $M_i$ to predict the very first interacting user $u_0$ (**Zero-Interaction Cold Start**).
- Position $t \ge 1$ consumes the shifted historical user embedding $\text{SeqUID}(u_{t-1})$ and applies a **strict upper-triangular causal attention mask** ($M^{\text{causal}}_{a,b} = -\infty$ for $b > a$) so that hidden state $h_{i,t}$ depends **only** on $(M_i, u_0, \dots, u_{t-1})$.
- Zero future information leakage is verified by automated output-invariance and gradient-invariance unit tests (`tests/test_causal_mask_leakage.py`).

### 2.3 User Representation Tower & Target Keys
For every existing user $u \in \{0, \dots, N_U - 1\}$, the platform maintains static upstream user-tower features $x_u$ alongside a learnable residual UID embedding $r_u$:
$$e_u = \frac{W_{\text{feat}} x_u + r_u}{\|W_{\text{feat}} x_u + r_u\|_2} \in \mathbb{S}^{d_{\text{emb}}-1}$$
where $W_{\text{feat}}$ is orthogonally initialized to preserve full-rank user-space geometry.

---

## 3. Joint Multi-Task Objective & Collapse Prevention

At every causal decoding position $t \in \{0, \dots, L-1\}$, let $\hat{v}_{i,t} = \text{Normalize}(\text{MLP}_{\text{next}}(h_{i,t}))$ be the predicted next-user vector and $k_{i,t}^+ = \text{sg}(e_{u_{i,t}})$ be the stop-gradient target vector of the true next interacting user $u_{i,t}$.

### 3.1 InfoNCE Contrastive Loss ($\mathcal{L}_{\text{InfoNCE}}$)
Drives global retrieval separation across the entire user catalog using in-batch negatives (and cross-GPU `all_gather` negatives in multi-GPU DDP), explicitly masking out accidental false negatives where a negative sample shares the same UID as $u_{i,t}$:
$$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{BL}\sum_{i=1}^{B}\sum_{t=0}^{L-1} \log \frac{\exp\big(\hat{v}_{i,t}^\top k_{i,t}^+ / \tau\big)}{\exp\big(\hat{v}_{i,t}^\top k_{i,t}^+ / \tau\big) + \sum_{n \in \mathcal{N}_{i,t}} \exp\big(\hat{v}_{i,t}^\top k_n / \tau\big)}$$

### 3.2 Exposure-Interaction BCE Loss ($\mathcal{L}_{\text{BCE}}$)
In real short-video systems, impression logs provide **exposed non-interacting users**—predominantly semi-hard candidates surfaced by coarse retrieval who chose not to engage. Given positive user $u_{i,t}$ and exposed negatives $\{u_{i,t,m}^-\}_{m=1}^{M}$, the interaction head computes:
$$s(h_{i,t}, e_u) = \text{MLP}_{\text{bce}}\big([W_h h_{i,t},\, e_u,\, (W_h h_{i,t}) \odot e_u]\big) + \gamma\, \hat{v}_{i,t}^\top e_u$$
and minimizes weighted binary cross-entropy, sharpening local discrimination within the target interest cluster.

### 3.3 Position-wise UID Regression Loss ($\mathcal{L}_{\text{UID-Reg}}$)
Directly aligns the predicted next-user vector $\hat{v}_{i,t}$ to the target user embedding at every causal step $t$:
$$\mathcal{L}_{\text{UID-Reg}} = \frac{1}{BL}\sum_{i,t} \Big[\text{SmoothL1}\big(\hat{v}_{i,t},\, \text{sg}(e_{u_{i,t}})\big) + \big(1 - \hat{v}_{i,t}^\top \text{sg}(e_{u_{i,t}})\big)\Big]$$

### 3.4 Why Stop-Gradient (`sg`) Prevents Representation Collapse
Consider the gradient of $\mathcal{L}_{\text{UID-Reg}}$ with respect to a target user embedding $e_u$ when `stop_grad=False`:
$$\frac{\partial \mathcal{L}_{\text{UID-Reg}}}{\partial e_u} \propto \sum_{(i,t): u_{i,t}=u} (e_u - \hat{v}_{i,t})$$
Because both $\hat{v}_{i,t}$ and $e_u$ are free to move toward each other, minimizing this symmetric regression objective pulls distinct user embeddings toward the mean predicted item-cluster vector—shrinking the singular value spectrum of the user catalog matrix $E_U$ (**partial representation collapse**). Applying **Stop-Gradient** (`target_vecs.detach()`) breaks this degenerate co-adaptation loop, preserving high spectral **Effective Rank** and strong **Hyperspherical Uniformity** while still allowing clean sequential-modeling gradients to flow into the Decoder's input UID embeddings.

### 3.5 Combined Objective
$$\mathcal{L}_{\text{total}} = \lambda_{\text{nce}} \mathcal{L}_{\text{InfoNCE}} + \lambda_{\text{bce}} \mathcal{L}_{\text{BCE}} + \lambda_{\text{reg}} \mathcal{L}_{\text{UID-Reg}}$$
Default weights: $\lambda_{\text{nce}} = 1.0$, $\lambda_{\text{bce}} = 1.2$, $\lambda_{\text{reg}} = 2.0$, $\tau = 0.07$.

---

## 4. Real Short-Video Validation Protocol (`KuaiRand-Pure`, Track C)

To validate generalization beyond controlled simulation, we invert Kuaishou's real short-video feed dataset (**KuaiRand-Pure**: 2.62M real impressions, 27,285 users, 7,583 videos) from classical `User → Video` logs into chronological `Video → User` cold-start sequences:

1. **Strict Zero-Leakage Cold-Start Features**:
   - Item Content Prefix attributes (`tag`, `upload_type`, `video_type`, `author_id`, `video_duration`, aspect ratio, `music_type`) are extracted **exclusively** from `video_features_basic_pure.csv`.
   - `video_features_statistic_pure.csv` (which contains post-exposure `show_cnt`, `play_cnt`, `like_cnt`) is **explicitly excluded** to eliminate any future interaction leakage.
2. **Chronological Unseen-Item Splits**:
   - Qualifying videos ($\ge 12$ unique chronological positive users and $\ge 8$ real exposed non-clicked impressions) are ordered chronologically by `(upload_dt, first_pos_time_ms, video_id)` and split into strictly disjoint **Train (75%) / Val (10%) / Test (15%)** sets.
3. **Leak-Free Warm Upstream User Tower**:
   - In production, users already possess warm profiles while newly uploaded videos are cold. We construct 128-dim upstream user representations by concatenating 112-dim randomized Truncated SVD embeddings (fitted **strictly on Train videos only** via row-normalized IDF weighting) with 16-dim standardized static user profiles (`user_features_pure.csv`).
4. **Real Exposed Non-Clicked Negatives**:
   - For each chronological positive engagement at step $t$, `exposed_neg_seq` samples $M = 8$ users from the **same video's real exposed non-clicked impressions** (`is_click == 0 & long_view == 0 & is_like == 0`) temporally closest to step $t$, providing authentic semi-hard impression negatives for $\mathcal{L}_{\text{BCE}}$.

---

## 5. Multi-Objective Value-Weighted NUR & `O(1)` Incremental KV-Cache Serving (Track D)

### 5.1 Engagement-Tier Conditioning & Value-Weighted Retrieval (Short-Drama / IAA Alignment)
In free short-drama / IAA (in-app advertising) feeds, retrieving a **deep-completion or interactive user** (`long_view`, watch ratio $\ge 0.8$, `like/follow`) yields substantially higher retention and monetization value than a shallow bounce click. We extend NUR along three complementary axes:
- **Causal Engagement-Tier Conditioning**: Each historical positive feedback user $u_{t-1}$ carries a discrete engagement tier $g_{t-1} \in \{0: \text{shallow click}, 1: \text{deep watch/completion}, 2: \text{interactive like/follow/comment}\}$, embedded and added to decoder input $t$ (strictly right-shifted so future tiers never leak).
- **Value-Weighted Contrastive & Regression Objectives**: Per-position InfoNCE, Exposure BCE, and UID Regression losses are weighted by normalized engagement value $w_{i,t} \in \{1.0, 2.0, 3.0\}$:
  $$\mathcal{L}_{\text{InfoNCE}}^{\text{val}} = \frac{\sum_{i,t} w_{i,t}\, \ell_{\text{InfoNCE}}(i,t)}{\sum_{i,t} w_{i,t}}$$
- **Auxiliary High-Value Prediction Head**: Predicts $P(g_{i,t} \ge 1 \mid h_{i,t})$ via BCE, shaping hidden state $h_{i,t}$ toward deep-engagement audience clusters.

### 5.2 `O(1)` Incremental KV-Cache Online Serving
During live cold-start traffic ramp-up, a new video/drama arrives at $t = 0$ and receives streaming positive-feedback events $u_0, u_1, \dots, u_{t-1}$ one by one. Re-running the full Encoder-Decoder from scratch on every new event costs $O(K^2 + t^2)$ compute. Instead, `NURTransformer.init_kv_cache` + `decode_step_kv_cache`:
1. Encodes the Content Prefix $M_i \in \mathbb{R}^{K \times d}$ **once** at upload time and precomputes all decoder layers' static **Cross-Attention Keys & Values** $(K^{\text{cross}}_\ell, V^{\text{cross}}_\ell)$.
2. On each incoming positive feedback user $u_{t-1}$, projects only the single new token $x_t \in \mathbb{R}^{1 \times d}$, appends $(k_{\ell,t}, v_{\ell,t})$ to the per-layer causal **Self-Attention KV-Cache** in $O(1)$ memory, and executes single-query SDPA over $t+1$ cached keys.
3. Shares **100% of existing model parameters** with verified numerical equivalence ($\max|\Delta| < 10^{-4}$ vs. full causal forward pass).
