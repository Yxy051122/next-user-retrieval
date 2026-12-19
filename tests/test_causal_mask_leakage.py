"""Strict verification that causal masking eliminates future-user information leakage."""

from __future__ import annotations

import torch

from nur.config import DataConfig, ModelConfig
from nur.models.nur_transformer import NURTransformer


def _make_batch(B: int = 4, L: int = 8, num_users: int = 128) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(123)
    return {
        "category_id": torch.randint(0, 8, (B,), generator=g),
        "subcategory_id": torch.randint(0, 16, (B,), generator=g),
        "tag_ids": torch.randint(0, 32, (B, 4), generator=g),
        "creator_tier": torch.randint(0, 4, (B,), generator=g),
        "duration_bucket": torch.randint(0, 4, (B,), generator=g),
        "content_dense": torch.randn((B, 16), generator=g),
        "pos_user_seq": torch.randint(0, num_users, (B, L), generator=g),
    }


def test_causal_mask_zero_future_output_leakage() -> None:
    dcfg = DataConfig(
        num_users=128,
        seq_len=8,
        user_feat_dim=32,
        content_dense_dim=16,
        num_categories=8,
        num_subcategories=16,
        num_tags=32,
        num_creator_tiers=4,
        num_duration_buckets=4,
    )
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=2,
        d_ff=128,
        dropout=0.0,
        user_emb_dim=32,
        causal_mask=True,
    )
    model = NURTransformer(dcfg, mcfg).eval()
    batch_a = _make_batch(B=4, L=8, num_users=128)
    batch_b = {k: v.clone() for k, v in batch_a.items()}

    # Perturb future positive users at indices t >= 3 (which should NOT affect predictions for t <= 3)
    split_t = 3
    batch_b["pos_user_seq"][:, split_t:] = (batch_b["pos_user_seq"][:, split_t:] + 17) % 128

    with torch.no_grad():
        out_a = model(batch_a)["pred_vecs"]
        out_b = model(batch_b)["pred_vecs"]

    # Remember: decoder input at step t is [BOS, u_0, ..., u_{t-1}], so changing u_{split_t..L-1}
    # must produce IDENTICAL predictions at steps 0..split_t!
    diff_past = (out_a[:, : split_t + 1] - out_b[:, : split_t + 1]).abs().max().item()
    diff_future = (out_a[:, split_t + 1 :] - out_b[:, split_t + 1 :]).abs().max().item()

    assert diff_past < 1e-6, f"Causal leakage detected! max diff at past/current steps = {diff_past}"
    assert diff_future > 1e-3, "Perturbing history had no effect on later steps"


def test_causal_mask_zero_future_gradient_leakage() -> None:
    dcfg = DataConfig(
        num_users=64,
        seq_len=6,
        user_feat_dim=16,
        content_dense_dim=16,
        num_categories=8,
        num_subcategories=16,
        num_tags=32,
        num_creator_tiers=4,
        num_duration_buckets=4,
    )
    mcfg = ModelConfig(
        d_model=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        d_ff=64,
        dropout=0.0,
        user_emb_dim=16,
        causal_mask=True,
    )
    model = NURTransformer(dcfg, mcfg).eval()
    batch = _make_batch(B=2, L=6, num_users=64)
    memory = model.encode_prefix(batch)
    dec_in = model.build_decoder_inputs(batch["pos_user_seq"]).detach().requires_grad_(True)

    L = batch["pos_user_seq"].size(1)
    mask = torch.triu(torch.ones((L, L), dtype=torch.bool), diagonal=1)
    hidden = model.decoder(tgt=dec_in, memory=memory, tgt_mask=mask, tgt_is_causal=True)

    # Backprop solely from step t = 2
    loss_t2 = hidden[:, 2, :].sum()
    loss_t2.backward()

    grad_future = dec_in.grad[:, 3:, :].abs().max().item()
    grad_past = dec_in.grad[:, :3, :].abs().max().item()
    assert grad_future == 0.0, f"Gradient leaked from future positions: {grad_future}"
    assert grad_past > 0.0, "Expected non-zero gradient on past/current positions"


def test_non_causal_decoder_does_leak_future_tokens() -> None:
    """Negative control confirming our leakage test detects unmasked future attention."""
    dcfg = DataConfig(
        num_users=128,
        seq_len=8,
        user_feat_dim=32,
        content_dense_dim=16,
        num_categories=8,
        num_subcategories=16,
        num_tags=32,
        num_creator_tiers=4,
        num_duration_buckets=4,
    )
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=2,
        d_ff=128,
        dropout=0.0,
        user_emb_dim=32,
        causal_mask=False,
    )
    model = NURTransformer(dcfg, mcfg).eval()
    batch_a = _make_batch(B=4, L=8, num_users=128)
    batch_b = {k: v.clone() for k, v in batch_a.items()}
    batch_b["pos_user_seq"][:, 3:] = (batch_b["pos_user_seq"][:, 3:] + 17) % 128

    with torch.no_grad():
        out_a = model(batch_a)["pred_vecs"]
        out_b = model(batch_b)["pred_vecs"]

    diff_t0 = (out_a[:, 0] - out_b[:, 0]).abs().max().item()
    assert diff_t0 > 1e-4, "Unmasked decoder should exhibit future token leakage"
