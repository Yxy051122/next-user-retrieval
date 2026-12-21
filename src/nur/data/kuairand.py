"""Real Short-Video Dataset Pipeline: KuaiRand-Pure -> Item-Centric Cold-Start NUR.

Inverts Kuaishou's real short-video feed logs (KuaiRand-Pure: 2.62M real impressions,
27,285 users, 7,583 videos) into chronological item-centric cold-start user sequences:
  - Strictly EXCLUDES `video_features_statistic_pure.csv` (post-exposure stats) to guarantee
    zero cold-start leakage.
  - Strictly disjoint chronological video splits by (upload_dt, first_pos_time_ms, video_id):
      Train (oldest 75% videos) | Val (next 10%) | Test (newest 15% strictly unseen videos).
  - Leak-free warm upstream User Representation features [num_users, 64]:
      32 dims static user profiles (`user_features_pure.csv`)
    + 32 dims Truncated SVD fitted STRICTLY on Train videos only.
  - Real exposed non-clicked negative users (`is_click==0 & long_view==0 & is_like==0`)
    sampled from each video's own impression log (temporally matched to each step t).
  - Multi-tier engagement labels aligned with short-video / short-drama IAA objectives:
      tier 0 (weight 1.0): shallow click
      tier 1 (weight 2.0): deep watch (`long_view == 1` or completion ratio >= 0.8)
      tier 2 (weight 3.0): high-value interactive (`like / follow / comment / forward`)
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from nur.config import DataConfig


def _safe_float(val: str, default: float = 0.0) -> float:
    if val is None or val == "" or val == "UNKNOWN":
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def _randomized_sparse_svd_users(
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    num_users: int,
    num_train_videos: int,
    rank: int = 32,
    seed: int = 2026,
    n_iter: int = 5,
) -> np.ndarray:
    """Fast pure-NumPy/PyTorch randomized Truncated SVD on sparse (User x TrainVideo) matrix.

    Fitted STRICTLY on training videos so val/test unseen videos have zero leakage.
    """
    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    values = torch.tensor(vals, dtype=torch.float32)
    mat = torch.sparse_coo_tensor(
        indices, values, size=(num_users, num_train_videos)
    ).coalesce()
    mat_t = mat.transpose(0, 1).coalesce()

    g = torch.Generator().manual_seed(seed)
    k = rank + 8
    omega = torch.randn((num_train_videos, k), generator=g)

    # Power iterations: Y = (A A^T)^q A Omega
    Y = torch.sparse.mm(mat, omega)
    Q, _ = torch.linalg.qr(Y)
    for _ in range(n_iter):
        Z = torch.sparse.mm(mat_t, Q)
        Q_z, _ = torch.linalg.qr(Z)
        Y = torch.sparse.mm(mat, Q_z)
        Q, _ = torch.linalg.qr(Y)

    # Small projected matrix B = Q^T A  [k, V] -> compute SVD of B^T = A^T Q [V, k]
    Bt = torch.sparse.mm(mat_t, Q)  # [V, k]
    _, S, Vh = torch.linalg.svd(Bt, full_matrices=False)
    # Left singular vectors of A are U = Q @ Vh^T; U * S gives the optimal rank-r
    # Eckart-Young approximation of the Train-only User-User cosine matrix A @ A^T.
    U = (Q @ Vh.t())[:, :rank] * S[:rank].clamp_min(1e-6).unsqueeze(0)
    U = torch.nn.functional.normalize(U, dim=-1)
    return U.numpy().astype(np.float32)


def build_kuairand_coldstart_bundle(
    data_dir: Path | str,
    cache_path: Path | str | None = None,
    seq_len: int = 12,
    num_exposed_negatives: int = 8,
    train_ratio: float = 0.75,
    val_ratio: float = 0.10,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Parse KuaiRand-Pure CSVs into a leak-free item-centric cold-start bundle."""
    if cache_path is not None and Path(cache_path).exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    root = Path(data_dir)
    if (root / "data").exists():
        root = root / "data"

    # 1. Load static user features (`user_features_pure.csv`)
    active_map = {
        "full_active": 3.0,
        "high_active": 2.0,
        "middle_active": 1.0,
        "low_active": 0.0,
    }
    raw_users: Dict[int, np.ndarray] = {}
    max_uid = -1
    with open(root / "user_features_pure.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            u = int(row["user_id"])
            max_uid = max(max_uid, u)
            vec = np.zeros(16, dtype=np.float32)
            vec[0] = active_map.get(row.get("user_active_degree", ""), 1.0)
            vec[1] = _safe_float(row.get("is_lowactive_period", "0"))
            vec[2] = _safe_float(row.get("is_live_streamer", "0"))
            vec[3] = _safe_float(row.get("is_video_author", "0"))
            vec[4] = math.log1p(max(0.0, _safe_float(row.get("follow_user_num", "0"))))
            vec[5] = math.log1p(max(0.0, _safe_float(row.get("fans_user_num", "0"))))
            vec[6] = math.log1p(max(0.0, _safe_float(row.get("friend_user_num", "0"))))
            vec[7] = math.log1p(max(0.0, _safe_float(row.get("register_days", "0"))))
            # Clean derived numerical activity/social indicators (no raw categorical ID noise)
            vec[8] = vec[5] - vec[4]  # log(fans / follow)
            vec[9] = vec[6] / (vec[4] + 1.0)
            vec[10] = vec[6] / (vec[5] + 1.0)
            vec[11] = 1.0 if vec[5] > 5.0 else 0.0
            vec[12] = 1.0 if vec[7] > 5.5 else 0.0
            vec[13] = 1.0 if vec[0] >= 2.0 else 0.0
            vec[14] = vec[4] * vec[0]
            vec[15] = vec[7] * vec[0]
            raw_users[u] = vec

    num_users = max_uid + 1
    user_static = np.zeros((num_users, 16), dtype=np.float32)
    for u, v in raw_users.items():
        user_static[u] = v
    # Standardize + L2 normalize static block
    u_mean = user_static.mean(axis=0, keepdims=True)
    u_std = user_static.std(axis=0, keepdims=True) + 1e-6
    user_static = (user_static - u_mean) / u_std
    user_static = user_static / (np.linalg.norm(user_static, axis=1, keepdims=True) + 1e-6)

    # 2. Load strictly cold-start observable video metadata (`video_features_basic_pure.csv` ONLY!)
    video_meta: Dict[int, Dict[str, Any]] = {}
    with open(root / "video_features_basic_pure.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vid = int(row["video_id"])
            tags = [
                t.strip()
                for t in (row.get("tag") or "").split(",")
                if t.strip() and t.strip() != "UNKNOWN"
            ]
            video_meta[vid] = {
                "author_id": row.get("author_id", "0"),
                "video_type": row.get("video_type", "UNKNOWN"),
                "upload_dt": row.get("upload_dt", "2022-04-09"),
                "upload_type": row.get("upload_type", "UNKNOWN"),
                "duration": max(0.0, _safe_float(row.get("video_duration", "0"))),
                "width": max(1.0, _safe_float(row.get("server_width", "720"), 720.0)),
                "height": max(1.0, _safe_float(row.get("server_height", "1280"), 1280.0)),
                "music_type": row.get("music_type", "UNKNOWN") or "UNKNOWN",
                "tags": tags,
            }

    # 3. Scan real impression logs and invert into per-video chronological events
    log_files = [
        "log_standard_4_08_to_4_21_pure.csv",
        "log_standard_4_22_to_5_08_pure.csv",
        "log_random_4_22_to_5_08_pure.csv",
    ]
    # Store tuples: (time_ms, user_id, tier) for positives; (time_ms, user_id) for real exposed negatives
    pos_events: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    neg_events: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    total_impressions = 0
    total_pos_raw = 0
    total_neg_raw = 0

    for fname in log_files:
        fpath = root / fname
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                total_impressions += 1
                u = int(row["user_id"])
                v = int(row["video_id"])
                if u >= num_users or v not in video_meta:
                    continue
                ts = int(row["time_ms"])
                is_click = int(row["is_click"])
                long_view = int(row["long_view"])
                is_like = int(row["is_like"])
                is_follow = int(row["is_follow"])
                is_comment = int(row["is_comment"])
                is_forward = int(row["is_forward"])
                play_ms = _safe_float(row["play_time_ms"])
                dur_ms = _safe_float(row["duration_ms"])
                comp_ratio = play_ms / dur_ms if dur_ms > 0.0 else 0.0

                is_pos = (
                    is_click == 1
                    or long_view == 1
                    or is_like == 1
                    or is_follow == 1
                    or is_comment == 1
                    or is_forward == 1
                )
                if is_pos:
                    total_pos_raw += 1
                    if is_like == 1 or is_follow == 1 or is_comment == 1 or is_forward == 1:
                        tier = 2
                    elif long_view == 1 or comp_ratio >= 0.8:
                        tier = 1
                    else:
                        tier = 0
                    pos_events[v].append((ts, u, tier))
                else:
                    total_neg_raw += 1
                    neg_events[v].append((ts, u))

    # 4. Deduplicate chronological positive users & filter qualifying cold-start videos
    qualifying: List[Tuple[str, int, int, List[Tuple[int, int, int]], List[Tuple[int, int]]]] = []
    for vid, pevs in pos_events.items():
        pevs.sort(key=lambda x: (x[0], x[1]))
        seen_u: set[int] = set()
        dedup_pos: List[Tuple[int, int, int]] = []
        for ts, u, tier in pevs:
            if u not in seen_u:
                seen_u.add(u)
                dedup_pos.append((ts, u, tier))
        if len(dedup_pos) < seq_len:
            continue

        nevs = neg_events.get(vid, [])
        if not nevs:
            continue
        nevs.sort(key=lambda x: (x[0], x[1]))
        seen_neg: set[int] = set()
        dedup_neg: List[Tuple[int, int]] = []
        for ts, u in nevs:
            if u not in seen_u and u not in seen_neg:
                seen_neg.add(u)
                dedup_neg.append((ts, u))
        if len(dedup_neg) < num_exposed_negatives:
            continue

        first_ts = dedup_pos[0][0]
        qualifying.append((video_meta[vid]["upload_dt"], first_ts, vid, dedup_pos, dedup_neg))

    # Chronological video ordering -> strictly disjoint cold-start splits
    qualifying.sort(key=lambda x: (x[0], x[1], x[2]))
    n_total = len(qualifying)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    train_items = qualifying[:n_train]
    val_items = qualifying[n_train : n_train + n_val]
    test_items = qualifying[n_train + n_val :]

    # Strict zero-overlap assertion
    train_vids = {x[2] for x in train_items}
    val_vids = {x[2] for x in val_items}
    test_vids = {x[2] for x in test_items}
    assert not (train_vids & val_vids)
    assert not (train_vids & test_vids)
    assert not (val_vids & test_vids)

    # 5. Build vocabularies & statistics STRICTLY from train videos (zero test leakage)
    tag_counter = Counter()
    subcat_counter = Counter()
    author_counter = Counter()
    music_counter = Counter()
    vtype_counter = Counter()
    train_durations = []

    for _, _, vid, _, _ in train_items:
        m = video_meta[vid]
        for t in m["tags"]:
            tag_counter[t] += 1
        subcat_counter[f"{m['video_type']}::{m['upload_type']}"] += 1
        author_counter[m["author_id"]] += 1
        music_counter[m["music_type"]] += 1
        vtype_counter[m["video_type"]] += 1
        train_durations.append(m["duration"])

    # Index 0 reserved for <UNK>
    tag_vocab = {t: i + 1 for i, (t, _) in enumerate(tag_counter.most_common())}
    subcat_vocab = {s: i + 1 for i, (s, _) in enumerate(subcat_counter.most_common())}
    author_vocab = {
        a: i + 1 for i, (a, cnt) in enumerate(author_counter.most_common()) if cnt >= 2
    }
    music_vocab = {m: i + 1 for i, (m, _) in enumerate(music_counter.most_common())}
    vtype_vocab = {vt: i + 1 for i, (vt, _) in enumerate(vtype_counter.most_common())}
    dur_quantiles = np.quantile(train_durations, np.linspace(0.125, 0.875, 7))

    # 6. Compute leak-free Train-only Collaborative SVD for warm upstream user tower
    svd_rows: List[int] = []
    svd_cols: List[int] = []
    svd_vals: List[float] = []
    user_train_pop = np.zeros(num_users, dtype=np.float32)

    for v_idx, (_, _, _, dedup_pos, _) in enumerate(train_items):
        for _, u, tier in dedup_pos:
            w = 1.0 + 0.5 * float(tier)
            svd_rows.append(u)
            svd_cols.append(v_idx)
            svd_vals.append(w)
            user_train_pop[u] += 1.0

    # Row-normalized IDF-weighted sparse (User x TrainVideo) matrix (strictly Train-only)
    rows_arr = np.array(svd_rows, dtype=np.int64)
    cols_arr = np.array(svd_cols, dtype=np.int64)
    col_counts = np.bincount(cols_arr, minlength=len(train_items)).astype(np.float32)
    idf = 1.0 / np.sqrt(col_counts + 5.0)
    vals_idf = np.array(svd_vals, dtype=np.float32) * idf[cols_arr]
    row_sq = np.zeros(num_users, dtype=np.float32)
    np.add.at(row_sq, rows_arr, vals_idf * vals_idf)
    row_norm = np.sqrt(np.maximum(row_sq, 1e-12))
    svd_vals_weighted = vals_idf / row_norm[rows_arr]

    user_svd = _randomized_sparse_svd_users(
        rows=rows_arr,
        cols=cols_arr,
        vals=svd_vals_weighted,
        num_users=num_users,
        num_train_videos=len(train_items),
        rank=112,
        seed=seed,
        n_iter=6,
    )
    # 128-dim leak-free warm User Representation = 112d Train-only collaborative SVD + 16d clean static
    user_features = np.concatenate(
        [0.95 * user_svd, 0.25 * user_static], axis=1
    ).astype(np.float32)
    user_features = user_features / (
        np.linalg.norm(user_features, axis=1, keepdims=True) + 1e-6
    )

    # 7. Pack splits into tensors (first `seq_len` chronological positive users per video)
    rng = np.random.default_rng(seed)
    tier_weights = {0: 1.0, 1: 2.0, 2: 3.0}

    def _encode_split(
        items: List[Tuple[str, int, int, List[Tuple[int, int, int]], List[Tuple[int, int]]]]
    ) -> Dict[str, torch.Tensor]:
        N = len(items)
        cat_ids = np.zeros(N, dtype=np.int64)
        subcat_ids = np.zeros(N, dtype=np.int64)
        tag_ids = np.zeros((N, 4), dtype=np.int64)
        creator_ids = np.zeros(N, dtype=np.int64)
        dur_ids = np.zeros(N, dtype=np.int64)
        dense = np.zeros((N, 32), dtype=np.float32)

        pos_seq = np.zeros((N, seq_len), dtype=np.int64)
        tier_seq = np.zeros((N, seq_len), dtype=np.int64)
        weight_seq = np.zeros((N, seq_len), dtype=np.float32)
        hv_seq = np.zeros((N, seq_len), dtype=np.float32)
        neg_seq = np.zeros((N, seq_len, num_exposed_negatives), dtype=np.int64)
        vids_out = np.zeros(N, dtype=np.int64)

        for i, (_, _, vid, dedup_pos, dedup_neg) in enumerate(items):
            vids_out[i] = vid
            m = video_meta[vid]
            mapped_tags = [tag_vocab.get(t, 0) for t in m["tags"]]
            cat_ids[i] = mapped_tags[0] if mapped_tags else 0
            for j in range(min(4, len(mapped_tags))):
                tag_ids[i, j] = mapped_tags[j]
            subcat_ids[i] = subcat_vocab.get(f"{m['video_type']}::{m['upload_type']}", 0)
            creator_ids[i] = author_vocab.get(m["author_id"], 0)
            dur_ids[i] = int(np.searchsorted(dur_quantiles, m["duration"]))

            # Strictly cold-start dense vector (32 dims)
            aspect = m["width"] / max(1.0, m["height"])
            dense[i, 0] = math.log1p(m["duration"]) / 12.0
            dense[i, 1] = m["width"] / 1080.0
            dense[i, 2] = m["height"] / 1920.0
            dense[i, 3] = min(3.0, aspect)
            dense[i, 4] = 1.0 if m["height"] >= m["width"] else 0.0
            dense[i, 5] = float(len(m["tags"])) / 4.0
            dense[i, 6] = 1.0 if creator_ids[i] > 0 else 0.0
            vt_idx = vtype_vocab.get(m["video_type"], 0)
            if vt_idx < 4:
                dense[i, 7 + vt_idx] = 1.0
            mt_idx = music_vocab.get(m["music_type"], 0)
            if mt_idx < 6:
                dense[i, 11 + mt_idx] = 1.0
            # Multi-hot hashed tag projection into slots 17..31
            for tid in mapped_tags:
                if tid > 0:
                    dense[i, 17 + (tid % 15)] += 1.0

            # Chronological first `seq_len` positive users
            seq_slice = dedup_pos[:seq_len]
            neg_ts_arr = np.array([x[0] for x in dedup_neg], dtype=np.int64)
            neg_u_arr = np.array([x[1] for x in dedup_neg], dtype=np.int64)
            n_negs = len(neg_u_arr)

            for t, (ts_t, u_t, tier_t) in enumerate(seq_slice):
                pos_seq[i, t] = u_t
                tier_seq[i, t] = tier_t
                weight_seq[i, t] = tier_weights[tier_t]
                hv_seq[i, t] = 1.0 if tier_t >= 1 else 0.0

                # Sample real exposed negatives temporally near step t
                if n_negs <= num_exposed_negatives:
                    chosen = neg_u_arr[:num_exposed_negatives]
                else:
                    center = int(np.searchsorted(neg_ts_arr, ts_t))
                    win_half = max(num_exposed_negatives * 2, 16)
                    lo = max(0, center - win_half)
                    hi = min(n_negs, center + win_half)
                    if hi - lo < num_exposed_negatives:
                        lo = 0
                        hi = n_negs
                    pool = neg_u_arr[lo:hi]
                    chosen = rng.choice(pool, size=num_exposed_negatives, replace=False)
                neg_seq[i, t] = chosen

        return {
            "item_id": torch.from_numpy(vids_out),
            "category_id": torch.from_numpy(cat_ids),
            "subcategory_id": torch.from_numpy(subcat_ids),
            "tag_ids": torch.from_numpy(tag_ids),
            "creator_tier": torch.from_numpy(creator_ids),
            "duration_bucket": torch.from_numpy(dur_ids),
            "content_dense": torch.from_numpy(dense),
            "pos_user_seq": torch.from_numpy(pos_seq),
            "engagement_tier": torch.from_numpy(tier_seq),
            "engagement_weight": torch.from_numpy(weight_seq),
            "high_value_label": torch.from_numpy(hv_seq),
            "exposed_neg_seq": torch.from_numpy(neg_seq),
        }

    train_split = _encode_split(train_items)
    val_split = _encode_split(val_items)
    test_split = _encode_split(test_items)

    # Also store train positive sequences (full length) for ItemCF co-occurrence baseline
    train_pos_lists = [[u for _, u, _ in x[3]] for x in train_items]

    data_cfg = DataConfig(
        num_users=num_users,
        num_train_items=len(train_items),
        num_val_items=len(val_items),
        num_test_items=len(test_items),
        seq_len=seq_len,
        latent_dim=64,
        user_feat_dim=128,
        content_dense_dim=32,
        num_categories=len(tag_vocab) + 1,
        num_subcategories=len(subcat_vocab) + 1,
        num_tags=len(tag_vocab) + 1,
        tags_per_item=4,
        num_creator_tiers=len(author_vocab) + 1,
        num_duration_buckets=8,
        num_exposed_negatives=num_exposed_negatives,
        data_seed=seed,
    )

    bundle = {
        "data_cfg": data_cfg,
        "user_features": torch.from_numpy(user_features),
        "user_train_pop": torch.from_numpy(user_train_pop),
        "train_pos_lists": train_pos_lists,
        "train": train_split,
        "val": val_split,
        "test": test_split,
        "meta": {
            "dataset": "KuaiRand-Pure",
            "total_impressions": total_impressions,
            "total_pos_raw": total_pos_raw,
            "total_neg_raw": total_neg_raw,
            "num_users": num_users,
            "num_qualifying_videos": n_total,
            "num_train_videos": len(train_items),
            "num_val_videos": len(val_items),
            "num_test_videos": len(test_items),
            "seq_len": seq_len,
            "num_exposed_negatives": num_exposed_negatives,
            "num_tags": len(tag_vocab),
            "num_authors_known": len(author_vocab),
            "high_value_ratio_test": float(test_split["high_value_label"].mean().item()),
            "excluded_leakage_files": ["video_features_statistic_pure.csv"],
        },
    }

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(bundle, cache_path)
    return bundle


class KuaiRandColdStartDataset(Dataset):
    """PyTorch Dataset wrapper for preprocessed KuaiRand item-centric cold-start tensors."""

    def __init__(self, split_tensors: Dict[str, torch.Tensor]) -> None:
        self.data = split_tensors
        self.n = int(split_tensors["pos_user_seq"].size(0))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.data.items()}
