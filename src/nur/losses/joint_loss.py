"""Joint Multi-Task Loss for Next-User Retrieval.

Combines three complementary objectives:
  1. InfoNCE Contrastive Loss (with optional multi-GPU DDP all-gather negatives & false-negative masking)
  2. Exposure-Interaction BCE Loss (discriminates positive engagements vs. hard/random exposed negatives)
  3. Position-wise UID Regression Loss (SmoothL1 + cosine alignment at every causal decoding step t)

Consumes `target_vecs` and `exposure_logits` produced inside `NURTransformer.forward()` so
multi-GPU PyTorch DDP executes 100% of parameter graphs inside `DDP.forward()`.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from nur.config import LossConfig


def _all_gather_with_local_grad(
    tensor: torch.Tensor,
    uids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """All-gather key embeddings and UIDs across DDP ranks while preserving local grad."""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor, uids, 0
    world_size = dist.get_world_size()
    if world_size <= 1:
        return tensor, uids, 0

    rank = dist.get_rank()
    gathered_k = [torch.empty_like(tensor) for _ in range(world_size)]
    gathered_u = [torch.empty_like(uids) for _ in range(world_size)]
    dist.all_gather(gathered_k, tensor.detach())
    dist.all_gather(gathered_u, uids)
    gathered_k[rank] = tensor
    return torch.cat(gathered_k, dim=0), torch.cat(gathered_u, dim=0), rank


class NURJointLoss(nn.Module):
    def __init__(self, loss_cfg: LossConfig, stop_grad: bool = True) -> None:
        super().__init__()
        self.cfg = loss_cfg
        self.stop_grad = stop_grad

    def _compute_infonce(
        self,
        pred_vecs: torch.Tensor,
        target_vecs: torch.Tensor,
        pos_uids: torch.Tensor,
    ) -> torch.Tensor:
        q = pred_vecs.reshape(-1, pred_vecs.size(-1)).float()
        k_local = target_vecs.reshape(-1, target_vecs.size(-1)).float()
        u_local = pos_uids.reshape(-1)
        N = q.size(0)

        if self.cfg.all_gather_negatives:
            all_k, all_u, rank = _all_gather_with_local_grad(k_local, u_local)
        else:
            all_k, all_u, rank = k_local, u_local, 0

        total_keys = all_k.size(0)
        cap = self.cfg.num_inbatch_neg_cap
        if cap > 0 and total_keys > cap:
            pos_logits = (q * k_local).sum(dim=-1, keepdim=True) / self.cfg.infonce_temp
            neg_idx = torch.randint(0, total_keys, (cap,), device=q.device)
            neg_k = all_k[neg_idx]
            neg_u = all_u[neg_idx]
            neg_logits = (q @ neg_k.t()) / self.cfg.infonce_temp
            false_neg = u_local.unsqueeze(1) == neg_u.unsqueeze(0)
            neg_logits = neg_logits.masked_fill(false_neg, -1e9)
            logits = torch.cat([pos_logits, neg_logits], dim=1)
            labels = torch.zeros(N, dtype=torch.long, device=q.device)
            return F.cross_entropy(logits, labels)

        logits = (q @ all_k.t()) / self.cfg.infonce_temp
        pos_indices = torch.arange(N, device=q.device) + rank * N
        pos_mask = torch.zeros_like(logits, dtype=torch.bool)
        pos_mask.scatter_(1, pos_indices.unsqueeze(1), True)
        same_uid = u_local.unsqueeze(1) == all_u.unsqueeze(0)
        logits = logits.masked_fill(same_uid & (~pos_mask), -1e9)
        return F.cross_entropy(logits, pos_indices)

    def _compute_exposure_bce(self, exposure_logits: torch.Tensor) -> torch.Tensor:
        logits = exposure_logits.float()
        targets = torch.zeros_like(logits)
        targets[..., 0] = 1.0
        weights = torch.ones_like(logits)
        weights[..., 0] = self.cfg.bce_pos_weight
        return F.binary_cross_entropy_with_logits(logits, targets, weight=weights)

    def _compute_uid_regression(
        self,
        pred_vecs: torch.Tensor,
        target_vecs: torch.Tensor,
    ) -> torch.Tensor:
        p = pred_vecs.float()
        t = target_vecs.float()
        smooth_l1 = F.smooth_l1_loss(p, t, beta=0.15)
        cos_loss = (1.0 - (p * t).sum(dim=-1)).mean()
        return smooth_l1 + cos_loss

    def forward(
        self,
        model: nn.Module,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        pred_vecs = outputs["pred_vecs"]
        target_vecs = outputs["target_vecs"]
        if self.stop_grad:
            target_vecs = target_vecs.detach()
        pos_uids = batch["pos_user_seq"]

        total_loss = pred_vecs.new_zeros((), dtype=torch.float32)

        if self.cfg.lambda_infonce > 0.0:
            loss_infonce = self._compute_infonce(pred_vecs, target_vecs, pos_uids)
            total_loss = total_loss + self.cfg.lambda_infonce * loss_infonce
        else:
            with torch.no_grad():
                loss_infonce = self._compute_infonce(pred_vecs, target_vecs, pos_uids)

        exposure_logits = outputs["exposure_logits"]
        if self.cfg.lambda_bce > 0.0:
            loss_bce = self._compute_exposure_bce(exposure_logits)
            total_loss = total_loss + self.cfg.lambda_bce * loss_bce
        else:
            with torch.no_grad():
                loss_bce = self._compute_exposure_bce(exposure_logits)

        if self.cfg.lambda_uid_reg > 0.0:
            loss_uid_reg = self._compute_uid_regression(pred_vecs, target_vecs)
            total_loss = total_loss + self.cfg.lambda_uid_reg * loss_uid_reg
        else:
            with torch.no_grad():
                loss_uid_reg = self._compute_uid_regression(pred_vecs, target_vecs)

        with torch.no_grad():
            pos_cos = (pred_vecs.float() * target_vecs.float()).sum(dim=-1).mean()

        return {
            "total_loss": total_loss,
            "loss_infonce": loss_infonce.detach(),
            "loss_bce": loss_bce.detach(),
            "loss_uid_reg": loss_uid_reg.detach(),
            "pos_cos_sim": pos_cos.detach(),
        }
