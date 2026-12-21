"""Unit tests for O(1) Incremental KV-Cache Serving, Value-Weighted NUR, and Two-Tower Baseline."""

from __future__ import annotations

import torch

from nur.config import DataConfig, LossConfig, ModelConfig
from nur.losses.joint_loss import NURJointLoss
from nur.models.baselines import TwoTowerMeanPoolModel
from nur.models.nur_transformer import NURTransformer


def _make_batch(B: int = 4, L: int = 10, U: int = 128, M: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(777)
    tiers = torch.randint(0, 3, (B, L), generator=g)
    weights = torch.where(tiers == 2, 3.0, torch.where(tiers == 1, 2.0, 1.0))
    hv = (tiers >= 1).float()
    return {
        "category_id": torch.randint(0, 8, (B,), generator=g),
        "subcategory_id": torch.randint(0, 16, (B,), generator=g),
        "tag_ids": torch.randint(0, 32, (B, 4), generator=g),
        "creator_tier": torch.randint(0, 4, (B,), generator=g),
        "duration_bucket": torch.randint(0, 4, (B,), generator=g),
        "content_dense": torch.randn((B, 16), generator=g),
        "pos_user_seq": torch.randint(0, U, (B, L), generator=g),
        "engagement_tier": tiers,
        "engagement_weight": weights,
        "high_value_label": hv,
        "exposed_neg_seq": torch.randint(0, U, (B, L, M), generator=g),
    }


def _dcfg(L: int = 10, U: int = 128) -> DataConfig:
    return DataConfig(
        num_users=U,
        seq_len=L,
        user_feat_dim=32,
        content_dense_dim=16,
        num_categories=8,
        num_subcategories=16,
        num_tags=32,
        num_creator_tiers=4,
        num_duration_buckets=4,
        num_exposed_negatives=4,
    )


def test_kv_cache_exact_equivalence_standard_nur() -> None:
    """Step-by-step incremental KV-Cache decoding must match full causal forward pass."""
    dcfg = _dcfg(L=10)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=3,
        d_ff=128,
        dropout=0.0,
        user_emb_dim=32,
        causal_mask=True,
    )
    model = NURTransformer(dcfg, mcfg).eval()
    batch = _make_batch(B=4, L=10)

    with torch.no_grad():
        full_out = model(batch)
        full_pred = full_out["pred_vecs"]      # [B, L, D]
        full_hid = full_out["hidden_states"]   # [B, L, d]

        cache = model.init_kv_cache(batch)
        step_preds = []
        step_hids = []
        for t in range(10):
            prev_u = None if t == 0 else batch["pos_user_seq"][:, t - 1]
            p_t, h_t, cache = model.decode_step_kv_cache(cache, prev_user_id=prev_u)
            step_preds.append(p_t)
            step_hids.append(h_t)

        inc_pred = torch.stack(step_preds, dim=1)
        inc_hid = torch.stack(step_hids, dim=1)

    max_pred_diff = (full_pred - inc_pred).abs().max().item()
    max_hid_diff = (full_hid - inc_hid).abs().max().item()
    assert max_pred_diff < 1e-4, f"KV-Cache pred_vecs mismatch: {max_pred_diff}"
    assert max_hid_diff < 1e-4, f"KV-Cache hidden_states mismatch: {max_hid_diff}"
    assert cache.step == 10


def test_kv_cache_exact_equivalence_engagement_tier_nur() -> None:
    """KV-Cache equivalence also holds with Engagement-Tier conditioning enabled."""
    dcfg = _dcfg(L=8)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=2,
        d_ff=128,
        dropout=0.0,
        user_emb_dim=32,
        causal_mask=True,
        use_engagement_tier=True,
        num_engagement_tiers=3,
    )
    model = NURTransformer(dcfg, mcfg).eval()
    batch = _make_batch(B=3, L=8)

    with torch.no_grad():
        full_pred = model(batch)["pred_vecs"]
        cache = model.init_kv_cache(batch)
        step_preds = []
        for t in range(8):
            prev_u = None if t == 0 else batch["pos_user_seq"][:, t - 1]
            prev_tier = None if t == 0 else batch["engagement_tier"][:, t - 1]
            p_t, _, cache = model.decode_step_kv_cache(
                cache, prev_user_id=prev_u, prev_tier=prev_tier
            )
            step_preds.append(p_t)
        inc_pred = torch.stack(step_preds, dim=1)

    diff = (full_pred - inc_pred).abs().max().item()
    assert diff < 1e-4, f"Engagement-tier KV-Cache mismatch: {diff}"


def test_engagement_tier_zero_future_leakage_and_value_loss() -> None:
    """Mutating future engagement tiers must not affect past/current predictions."""
    dcfg = _dcfg(L=8)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        d_ff=128,
        dropout=0.0,
        user_emb_dim=32,
        causal_mask=True,
        stop_grad=True,
        use_engagement_tier=True,
        num_engagement_tiers=3,
    )
    model = NURTransformer(dcfg, mcfg).eval()
    batch_a = _make_batch(B=4, L=8)
    batch_b = {k: v.clone() for k, v in batch_a.items()}
    split_t = 3
    batch_b["engagement_tier"][:, split_t:] = (batch_b["engagement_tier"][:, split_t:] + 1) % 3

    with torch.no_grad():
        out_a = model(batch_a)["pred_vecs"]
        out_b = model(batch_b)["pred_vecs"]

    diff_past = (out_a[:, : split_t + 1] - out_b[:, : split_t + 1]).abs().max().item()
    diff_future = (out_a[:, split_t + 1 :] - out_b[:, split_t + 1 :]).abs().max().item()
    assert diff_past < 1e-6, f"Future engagement tier leaked to past steps: {diff_past}"
    assert diff_future > 1e-4, "Engagement tier embedding had no effect on future steps"

    # Forward + backward with value-weighted joint loss & stop_grad
    model.train()
    lcfg = LossConfig(
        lambda_infonce=1.0,
        lambda_bce=0.5,
        lambda_uid_reg=0.6,
        all_gather_negatives=False,
        use_value_weights=True,
        lambda_value_head=0.4,
    )
    loss_fn = NURJointLoss(lcfg, stop_grad=True)
    losses = loss_fn(model, model(batch_a), batch_a)
    losses["total_loss"].backward()
    assert torch.isfinite(losses["total_loss"])
    assert losses["loss_value"].item() > 0.0
    assert model.user_tower.feat_proj.weight.grad is None
    assert model.engagement_tier_emb.weight.grad is not None


def test_two_tower_meanpool_baseline_strictly_causal() -> None:
    """Two-Tower + Mean-Pool baseline must also have zero future leakage."""
    dcfg = _dcfg(L=8)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        d_ff=128,
        dropout=0.0,
        user_emb_dim=32,
        stop_grad=True,
    )
    model = TwoTowerMeanPoolModel(dcfg, mcfg).eval()
    batch_a = _make_batch(B=4, L=8)
    batch_b = {k: v.clone() for k, v in batch_a.items()}
    split_t = 3
    batch_b["pos_user_seq"][:, split_t:] = (batch_b["pos_user_seq"][:, split_t:] + 11) % 128

    with torch.no_grad():
        out_a = model(batch_a)["pred_vecs"]
        out_b = model(batch_b)["pred_vecs"]

    diff_past = (out_a[:, : split_t + 1] - out_b[:, : split_t + 1]).abs().max().item()
    diff_future = (out_a[:, split_t + 1 :] - out_b[:, split_t + 1 :]).abs().max().item()
    assert diff_past < 1e-6, f"TwoTowerMeanPool leaked future tokens: {diff_past}"
    assert diff_future > 1e-4, "TwoTowerMeanPool ignored historical user mean-pool"
