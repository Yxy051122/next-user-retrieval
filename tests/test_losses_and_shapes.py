"""End-to-end tests for all 7 ablation configurations, tensor shapes, and masking invariances."""

from __future__ import annotations

import pytest
import torch

from nur.config import DataConfig, LossConfig, ModelConfig
from nur.losses.joint_loss import NURJointLoss
from nur.models.nur_transformer import NURTransformer


def _small_data_cfg() -> DataConfig:
    return DataConfig(
        num_users=128,
        seq_len=6,
        user_feat_dim=32,
        content_dense_dim=16,
        num_categories=8,
        num_subcategories=16,
        num_tags=32,
        num_creator_tiers=4,
        num_duration_buckets=4,
        num_exposed_negatives=4,
    )


def _batch(B: int = 8, L: int = 6, U: int = 128, M: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    return {
        "category_id": torch.randint(0, 8, (B,), generator=g),
        "subcategory_id": torch.randint(0, 16, (B,), generator=g),
        "tag_ids": torch.randint(0, 32, (B, 4), generator=g),
        "creator_tier": torch.randint(0, 4, (B,), generator=g),
        "duration_bucket": torch.randint(0, 4, (B,), generator=g),
        "content_dense": torch.randn((B, 16), generator=g),
        "pos_user_seq": torch.randint(0, U, (B, L), generator=g),
        "exposed_neg_seq": torch.randint(0, U, (B, L, M), generator=g),
    }


@pytest.mark.parametrize(
    "name,m_over,l_over",
    [
        ("full_model", {}, {}),
        ("no_prefix", {"use_prefix": False}, {}),
        ("no_seq_uid", {"use_seq_uid": False}, {}),
        ("no_infonce", {}, {"lambda_infonce": 0.0}),
        ("no_bce", {}, {"lambda_bce": 0.0}),
        ("no_uid_reg", {}, {"lambda_uid_reg": 0.0}),
        ("no_stop_grad", {"stop_grad": False}, {}),
    ],
)
def test_all_7_ablation_configs_forward_backward(name: str, m_over: dict, l_over: dict) -> None:
    dcfg = _small_data_cfg()
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_enc_layers=2, n_dec_layers=2, d_ff=128,
        dropout=0.0, user_emb_dim=32, **m_over,
    )
    lcfg = LossConfig(all_gather_negatives=False, **l_over)

    model = NURTransformer(dcfg, mcfg)
    criterion = NURJointLoss(lcfg, stop_grad=mcfg.stop_grad)
    batch = _batch()

    out = model(batch)
    assert out["pred_vecs"].shape == (8, 6, 32)
    norms = out["pred_vecs"].norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    losses = criterion(model, out, batch)
    assert torch.isfinite(losses["total_loss"]), f"Non-finite loss for {name}"
    losses["total_loss"].backward()


def test_no_prefix_invariance() -> None:
    dcfg = _small_data_cfg()
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_enc_layers=1, n_dec_layers=1, d_ff=128,
        dropout=0.0, user_emb_dim=32, use_prefix=False,
    )
    model = NURTransformer(dcfg, mcfg).eval()
    b1 = _batch()
    b2 = {k: v.clone() for k, v in b1.items()}
    b2["category_id"] = (b2["category_id"] + 3) % 8
    b2["content_dense"] = torch.randn_like(b2["content_dense"])

    with torch.no_grad():
        p1 = model(b1)["pred_vecs"]
        p2 = model(b2)["pred_vecs"]
    assert torch.allclose(p1, p2, atol=1e-6)


def test_no_seq_uid_invariance() -> None:
    dcfg = _small_data_cfg()
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_enc_layers=1, n_dec_layers=1, d_ff=128,
        dropout=0.0, user_emb_dim=32, use_seq_uid=False,
    )
    model = NURTransformer(dcfg, mcfg).eval()
    b1 = _batch()
    b2 = {k: v.clone() for k, v in b1.items()}
    b2["pos_user_seq"] = (b2["pos_user_seq"] + 19) % 128

    with torch.no_grad():
        p1 = model(b1)["pred_vecs"]
        p2 = model(b2)["pred_vecs"]
    assert torch.allclose(p1, p2, atol=1e-6)
