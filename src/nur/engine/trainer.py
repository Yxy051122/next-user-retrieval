"""Training & evaluation engine for Next-User Retrieval experiments."""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from nur.config import RunConfig
from nur.data.synthetic import NURDataset, SyntheticWorld
from nur.losses.joint_loss import NURJointLoss
from nur.metrics.retrieval import evaluate_retrieval
from nur.models.nur_transformer import NURTransformer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def run_single_experiment(
    run_cfg: RunConfig,
    world: SyntheticWorld,
    device: torch.device,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train one NUR configuration + seed and evaluate on unseen cold-start test items."""
    tcfg = run_cfg.train
    seed_everything(tcfg.seed)

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_ds = NURDataset(world.train)
    val_ds = NURDataset(world.val)
    test_ds = NURDataset(world.test)

    gen = torch.Generator()
    gen.manual_seed(tcfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=tcfg.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg.eval_batch_size,
        shuffle=False,
        num_workers=tcfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=tcfg.eval_batch_size,
        shuffle=False,
        num_workers=tcfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = NURTransformer(
        data_cfg=run_cfg.data,
        model_cfg=run_cfg.model,
        user_features=world.user_features,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if tcfg.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    criterion = NURJointLoss(
        loss_cfg=run_cfg.loss,
        stop_grad=run_cfg.model.stop_grad,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.lr,
        weight_decay=tcfg.weight_decay,
        fused=(device.type == "cuda"),
    )

    total_steps = tcfg.epochs * len(train_loader)
    warmup_steps = int(total_steps * tcfg.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_multiplier(s, total_steps, warmup_steps),
    )

    best_val_r5 = -1.0
    best_epoch = 0
    best_state = None
    history: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    total_items_seen = 0

    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_nce = 0.0
        ep_bce = 0.0
        ep_reg = 0.0
        ep_cos = 0.0
        n_batches = 0

        for batch in train_loader:
            batch_dev = {
                k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(tcfg.bf16 and device.type == "cuda"),
            ):
                out = model(batch_dev)
                losses = criterion(model, out, batch_dev)

            losses["total_loss"].backward()
            if tcfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            optimizer.step()
            scheduler.step()

            ep_loss += float(losses["total_loss"].detach().item())
            ep_nce += float(losses["loss_infonce"].item())
            ep_bce += float(losses["loss_bce"].item())
            ep_reg += float(losses["loss_uid_reg"].item())
            ep_cos += float(losses["pos_cos_sim"].item())
            n_batches += 1
            total_items_seen += int(batch_dev["pos_user_seq"].size(0))

        row: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": ep_loss / max(1, n_batches),
            "train_infonce": ep_nce / max(1, n_batches),
            "train_bce": ep_bce / max(1, n_batches),
            "train_uid_reg": ep_reg / max(1, n_batches),
            "train_pos_cos": ep_cos / max(1, n_batches),
            "lr": float(scheduler.get_last_lr()[0]),
        }

        if epoch % tcfg.eval_every == 0 or epoch == tcfg.epochs:
            val_metrics = evaluate_retrieval(
                model=model,
                loader=val_loader,
                device=device,
                topk_list=tcfg.topk_list,
                bf16=tcfg.bf16,
            )
            val_r5 = val_metrics["overall"]["recall@5"]
            row["val_recall@5"] = val_r5
            row["val_ndcg@5"] = val_metrics["overall"]["ndcg@5"]
            row["val_zero_r5"] = val_metrics["buckets"]["zero_interaction"]["recall@5"]
            row["val_exist_r5"] = val_metrics["buckets"]["existing_interaction"]["recall@5"]
            row["val_user_eff_rank"] = val_metrics["representation_health"]["user_effective_rank"]

            if val_r5 > best_val_r5:
                best_val_r5 = val_r5
                best_epoch = epoch
                raw = model._orig_mod if hasattr(model, "_orig_mod") else model
                best_state = {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}

            if verbose:
                print(
                    f"[{run_cfg.name} | seed={tcfg.seed} | {device}] "
                    f"ep {epoch:02d}/{tcfg.epochs} | loss={row['train_loss']:.4f} "
                    f"(nce={row['train_infonce']:.3f} bce={row['train_bce']:.3f} reg={row['train_uid_reg']:.3f}) "
                    f"| val R@5={val_r5*100:.2f}% (t=0: {row['val_zero_r5']*100:.2f}%, t>=1: {row['val_exist_r5']*100:.2f}%) "
                    f"| rank={row['val_user_eff_rank']:.1f}",
                    flush=True,
                )

        history.append(row)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_wall_sec = time.perf_counter() - t_start

    # Restore best validation checkpoint for final test evaluation
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    if best_state is not None:
        raw.load_state_dict(best_state)

    test_metrics = evaluate_retrieval(
        model=raw,
        loader=test_loader,
        device=device,
        topk_list=tcfg.topk_list,
        bf16=tcfg.bf16,
    )

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "config_name": run_cfg.name,
        "description": run_cfg.description,
        "seed": tcfg.seed,
        "best_epoch": best_epoch,
        "best_val_recall@5": best_val_r5,
        "test_metrics": test_metrics,
        "history": history,
        "system": {
            "device": str(device),
            "gpu_name": gpu_name,
            "num_params": int(num_params),
            "trainable_params": int(trainable_params),
            "train_wall_sec": round(train_wall_sec, 3),
            "avg_items_per_sec": round(total_items_seen / max(1e-6, train_wall_sec), 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "bf16": bool(tcfg.bf16),
        },
        "config": run_cfg.to_dict(),
    }
