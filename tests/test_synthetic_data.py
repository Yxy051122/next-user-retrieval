"""Verify cold-start split isolation, sequence uniqueness, and bucketed retrieval metrics."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from nur.config import DataConfig, ModelConfig
from nur.data.synthetic import NURDataset, build_synthetic_world
from nur.metrics.retrieval import evaluate_retrieval
from nur.models.nur_transformer import NURTransformer


def test_cold_start_disjoint_splits_and_sequence_integrity() -> None:
    cfg = DataConfig(
        num_users=256,
        num_train_items=64,
        num_val_items=16,
        num_test_items=24,
        seq_len=8,
        latent_dim=32,
        user_feat_dim=32,
        content_dense_dim=16,
        num_categories=8,
        num_subcategories=16,
        num_tags=32,
        num_exposed_negatives=4,
    )
    world = build_synthetic_world(cfg, device="cpu")

    train_ids = set(world.train.item_ids.tolist())
    val_ids = set(world.val.item_ids.tolist())
    test_ids = set(world.test.item_ids.tolist())

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Every item sequence should consist of distinct interacting users (sampling without replacement)
    for row in world.test.pos_user_seq:
        assert len(set(row.tolist())) == cfg.seq_len

    # Exposed negatives at step t must never equal the positive user u_t
    eq = world.test.exposed_neg_seq == world.test.pos_user_seq.unsqueeze(-1)
    assert not eq.any(), "Exposed negative collided with positive target user"

    # Verify bucketed retrieval evaluation counts
    mcfg = ModelConfig(
        d_model=32, n_heads=4, n_enc_layers=1, n_dec_layers=1, d_ff=64,
        dropout=0.0, user_emb_dim=32,
    )
    model = NURTransformer(cfg, mcfg, user_features=world.user_features)
    loader = DataLoader(NURDataset(world.test), batch_size=12, shuffle=False)
    metrics = evaluate_retrieval(model, loader, device=torch.device("cpu"), bf16=False)

    assert metrics["overall"]["count"] == 24 * 8
    assert metrics["buckets"]["zero_interaction"]["count"] == 24
    assert metrics["buckets"]["existing_interaction"]["count"] == 24 * 7
    assert len(metrics["step_trajectory"]) == 8
