"""Verify Stop-Gradient cleanly detaches target user embeddings in the joint loss."""

from __future__ import annotations

import torch

from nur.config import DataConfig, LossConfig, ModelConfig
from nur.losses.joint_loss import NURJointLoss
from nur.models.nur_transformer import NURTransformer


def _make_batch(B: int = 8, L: int = 6, U: int = 128, M: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(99)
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


def test_stop_gradient_blocks_target_projection_grad() -> None:
    dcfg = DataConfig(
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
    batch = _make_batch()

    # Case 1: stop_grad=True -> target_vecs detached, so feat_proj & target_uid_emb receive NO grad
    mcfg_sg = ModelConfig(
        d_model=64, n_heads=4, n_enc_layers=1, n_dec_layers=1, d_ff=128,
        dropout=0.0, user_emb_dim=32, stop_grad=True,
    )
    model_sg = NURTransformer(dcfg, mcfg_sg)
    loss_fn_sg = NURJointLoss(LossConfig(all_gather_negatives=False), stop_grad=True)
    losses_sg = loss_fn_sg(model_sg, model_sg(batch), batch)
    losses_sg["total_loss"].backward()

    assert model_sg.user_tower.feat_proj.weight.grad is None, (
        "With stop_grad=True, target feat_proj must not receive collapsing target gradients"
    )
    assert model_sg.user_tower.target_uid_emb.weight.grad is None, (
        "With stop_grad=True, target_uid_emb must not receive collapsing target gradients"
    )
    # Decoupled Sequential UID path should still train cleanly
    assert model_sg.user_tower.seq_uid_emb.weight.grad is not None
    assert model_sg.user_tower.seq_uid_emb.weight.grad.abs().sum().item() > 0.0

    # Case 2: stop_grad=False -> gradients flow directly into target feat_proj & target_uid_emb
    mcfg_nosg = ModelConfig(
        d_model=64, n_heads=4, n_enc_layers=1, n_dec_layers=1, d_ff=128,
        dropout=0.0, user_emb_dim=32, stop_grad=False,
    )
    model_nosg = NURTransformer(dcfg, mcfg_nosg)
    loss_fn_nosg = NURJointLoss(LossConfig(all_gather_negatives=False), stop_grad=False)
    losses_nosg = loss_fn_nosg(model_nosg, model_nosg(batch), batch)
    losses_nosg["total_loss"].backward()

    assert model_nosg.user_tower.feat_proj.weight.grad is not None
    assert model_nosg.user_tower.feat_proj.weight.grad.abs().sum().item() > 0.0
    assert model_nosg.user_tower.target_uid_emb.weight.grad is not None
    assert model_nosg.user_tower.target_uid_emb.weight.grad.abs().sum().item() > 0.0
