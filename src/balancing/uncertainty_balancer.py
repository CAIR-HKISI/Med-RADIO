"""
Uncertainty-based balancer for multi-teacher CLS distillation.

Reference:
    Kendall, Gal, Cipolla. "Multi-Task Learning Using Uncertainty to
    Weigh Losses for Scene Geometry and Semantics." CVPR 2018.

The user-provided ``AutomaticWeightedLoss`` formulation is used:

    L = sum_k [ 0.5 / s_k^2 * l_k  +  log(1 + s_k^2) ]

where each s_k is a learnable scalar (initialized to 1.0). The
``log(1 + s_k^2)`` regularizer (instead of the original ``log(s_k^2)``)
keeps the term non-negative and avoids the singularity at s_k -> 0,
which is the common stable variant.

In our multi-teacher distillation setting every teacher is symmetric
(no main/auxiliary split). For each teacher k we compute

    l_k = lam_cos * (1 - cos(s_proj_k, t_k)) + lam_l1 * SmoothL1(s_proj_k, t_k)

on ViT CLS tokens after a per-teacher linear projection, then feed the
K losses into the uncertainty weighting above.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AutomaticWeightedLoss(nn.Module):
    """Kendall-style uncertainty weighting over an arbitrary list of losses.

    L = sum_i [ 0.5 / params_i^2 * loss_i  +  log(1 + params_i^2) ]
    """

    def __init__(self, num: int = 2, init: float = 1.0, sigma_min: float = 0.1):
        super().__init__()
        if num <= 0:
            raise ValueError("num must be positive.")
        if sigma_min <= 0:
            raise ValueError("sigma_min must be positive.")
        self.num = num
        self.sigma_min = float(sigma_min)
        self.params = nn.Parameter(torch.full((num,), float(init)))

    def _sigma(self) -> torch.Tensor:
        """Effective sigma with a positive floor.

        ``params`` itself is unconstrained (so the optimizer sees a smooth
        landscape), but the effective sigma used in the loss is
        ``max(|params|, sigma_min)``. Without this floor, gradient can
        drive ``params`` toward 0, which makes ``0.5 / sigma^2`` blow up
        and corrupt encoder weights to NaN within a few steps.
        """
        return self.params.abs().clamp(min=self.sigma_min)

    def forward(self, *losses: torch.Tensor) -> torch.Tensor:
        if len(losses) != self.num:
            raise ValueError(
                f"AutomaticWeightedLoss expected {self.num} losses, "
                f"got {len(losses)}."
            )
        sigma = self._sigma()
        loss_sum = losses[0].new_zeros(())
        for i, loss in enumerate(losses):
            s2 = sigma[i] ** 2
            loss_sum = loss_sum + 0.5 / s2 * loss + torch.log(1.0 + s2)
        return loss_sum

    @torch.no_grad()
    def effective_weights(self) -> torch.Tensor:
        """Return current effective weights w_k = 0.5 / sigma_k^2 (no grad)."""
        sigma = self._sigma().detach()
        return 0.5 / (sigma ** 2)


class UncertaintyCLSBalancer(nn.Module):
    """Uncertainty-weighted multi-teacher CLS distillation balancer.

    Args:
        student_dim:    student CLS embed dim.
        teacher_dims:   list of teacher CLS embed dims (length K).
        lam_cos:        cosine loss weight inside each per-teacher loss.
        lam_l1:         smooth-L1 loss weight inside each per-teacher loss.
        sigma_init:     initial value of each learnable s_k (default 1.0).
        proj_bias:      bias in the per-teacher linear projector.
        smooth_l1_beta: beta of SmoothL1.
    """

    def __init__(
        self,
        student_dim: int,
        teacher_dims: Sequence[int],
        lam_cos: float = 0.9,
        lam_l1: float = 0.1,
        sigma_init: float = 1.0,
        sigma_min: float = 0.1,
        proj_bias: bool = False,
        smooth_l1_beta: float = 1.0,
    ):
        super().__init__()
        self.K = len(teacher_dims)
        if self.K == 0:
            raise ValueError("teacher_dims must contain at least one teacher.")

        self.student_dim = student_dim
        self.teacher_dims = list(teacher_dims)
        self.lam_cos = float(lam_cos)
        self.lam_l1 = float(lam_l1)
        self.smooth_l1_beta = float(smooth_l1_beta)

        self.projectors = nn.ModuleList(
            [nn.Linear(student_dim, d, bias=proj_bias) for d in self.teacher_dims]
        )
        self.awl = AutomaticWeightedLoss(num=self.K, init=sigma_init, sigma_min=sigma_min)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _ln(x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:])

    def _per_teacher_loss(
        self,
        s_cls: torch.Tensor,
        teacher_cls_list: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Return [K] per-teacher (cos + SmoothL1) loss, batch-mean reduced."""
        if len(teacher_cls_list) != self.K:
            raise ValueError(
                f"Expected {self.K} teachers, got {len(teacher_cls_list)}."
            )

        per_teacher = []
        for k, t_k in enumerate(teacher_cls_list):
            if t_k.shape[-1] != self.teacher_dims[k]:
                raise ValueError(
                    f"Teacher {k} CLS dim {t_k.shape[-1]} != configured "
                    f"{self.teacher_dims[k]}."
                )
            s_k = self.projectors[k](s_cls)
            s_k_n = self._ln(s_k)
            t_k_n = self._ln(t_k)

            cos_k = (1.0 - F.cosine_similarity(s_k_n, t_k_n, dim=-1)).mean()
            sl1_k = F.smooth_l1_loss(s_k_n, t_k_n, beta=self.smooth_l1_beta)
            per_teacher.append(self.lam_cos * cos_k + self.lam_l1 * sl1_k)

        return torch.stack(per_teacher, dim=0)  # [K]

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(
        self,
        s_cls: torch.Tensor,
        teacher_cls_list: Sequence[torch.Tensor],
        return_components: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[dict]]:
        """Compute the uncertainty-weighted multi-teacher distillation loss.

        Args:
            s_cls:             [B, D_s] student CLS token.
            teacher_cls_list:  list of K tensors [B, D_k].
            return_components: also return logging tensors.

        Returns:
            loss:    scalar tensor.
            w:       [K] effective weights w_k = 0.5 / s_k^2 (no grad).
            l_per:   [K] raw per-teacher losses (with grad).
            extra:   dict (or None) with logging-friendly tensors.
        """
        l_per = self._per_teacher_loss(s_cls, teacher_cls_list)  # [K], with grad
        loss = self.awl(*l_per.unbind(dim=0))

        w = self.awl.effective_weights()  # [K], no grad

        extra = None
        if return_components:
            extra = {
                "sigma": self.awl.params.detach().clone(),  # [K]
                "w": w,                                     # [K]
                "l_per": l_per.detach(),                    # [K]
            }

        return loss, w, l_per, extra

    # ------------------------------------------------------------------ #
    # convenience
    # ------------------------------------------------------------------ #
    def trainable_parameters(self) -> List[nn.Parameter]:
        """All parameters that should be added to the main optimizer."""
        return list(self.parameters())

    def param_groups(self, weight_decay: float = 0.05) -> List[dict]:
        """Return optimizer param-groups with awl.params in no-decay.

        ``awl.params`` are the learnable log-variance scalars. Applying
        weight decay to them shrinks them toward 0, which makes the
        effective weight ``0.5 / sigma^2`` blow up and destabilizes
        training.
        """
        no_decay, decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("awl."):
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay,    "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]


if __name__ == "__main__":
    awl = AutomaticWeightedLoss(2)
    print(list(awl.parameters()))
