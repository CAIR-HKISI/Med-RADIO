"""
Multi-teacher loss balancer for ViT CLS-token distillation.

Implements the adaptive instance-level teacher weighting from
AMTML-KD (Liu et al., Neurocomputing 2020) and combines it with the
common (cosine + SmoothL1) feature-distillation loss used in this repo.

Per-teacher loss for student CLS s and teacher k CLS t_k:
    l_k(b) = lam_cos * (1 - cos(s_k, t_k)) + lam_l1 * SmoothL1(s_k, t_k)

Adaptive per-instance per-teacher weights (sum_k mu = 1):
    mu_{b,k} = softmax_k( (beta_k * s_cls_b) @ W )

Total loss:
    L = mean_b sum_k mu_{b,k} * l_k(b)  -  ent_coef * H(mu)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherAdapter(nn.Module):
    """AMTML-KD adaptive teacher-weight head.

    Produces per-instance per-teacher weights mu in R^{B x K} from the
    student CLS token (or any [B, D] feature).
    """

    def __init__(self, num_teachers: int, student_dim: int, init_std: float = 0.01):
        super().__init__()
        self.num_teachers = num_teachers
        self.student_dim = student_dim
        # beta_k: one latent vector per teacher
        self.beta = nn.Parameter(torch.randn(num_teachers, student_dim) * init_std)
        # shared projection vector W
        self.W = nn.Parameter(torch.randn(student_dim, 1) * init_std)

    def forward(self, s_cls: torch.Tensor) -> torch.Tensor:
        # s_cls: [B, D]
        # latent_factor[k, b, :] = beta_k * s_cls_b
        lf = self.beta.unsqueeze(1) * s_cls.unsqueeze(0)        # [K, B, D]
        alpha = (lf @ self.W).squeeze(-1).transpose(0, 1)       # [B, K]
        return F.softmax(alpha, dim=1)


class AMTMLCLSBalancer(nn.Module):
    """Multi-teacher CLS-token distillation loss with adaptive weighting.

    Pipeline per step:
        1. Project the student CLS to each teacher's feature dim.
        2. LayerNorm both sides per teacher (scale alignment for SmoothL1).
        3. Compute (1 - cos) and SmoothL1 per teacher; combine with
           fixed (lam_cos, lam_l1).
        4. Optionally normalize per-teacher loss magnitudes (detach) so
           mu reflects "informativeness" rather than absolute scale.
        5. Compute mu from the student CLS and aggregate.
        6. Subtract an entropy bonus on mu to prevent collapse.

    Args:
        student_dim:    student CLS embed dim.
        teacher_dims:   list of teacher CLS embed dims (length K).
        lam_cos:        cosine loss weight (default 0.9).
        lam_l1:         smooth-L1 loss weight (default 0.1).
        ent_coef:       entropy regularization on mu (default 1e-3).
        loss_norm:      if True, divide per-teacher loss by its detached
                        batch-mean before weighting; balances teachers
                        with different intrinsic loss scales.
        proj_bias:      bias in the per-teacher linear projector.
        smooth_l1_beta: beta of SmoothL1 (default 1.0).
    """

    def __init__(
        self,
        student_dim: int,
        teacher_dims: Sequence[int],
        lam_cos: float = 0.9,
        lam_l1: float = 0.1,
        ent_coef: float = 5e-4,
        loss_norm: bool = False,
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
        self.ent_coef = float(ent_coef)
        self.loss_norm = bool(loss_norm)
        self.smooth_l1_beta = float(smooth_l1_beta)

        # One linear projector per teacher (student_dim -> teacher_dim_k).
        self.projectors = nn.ModuleList(
            [nn.Linear(student_dim, d, bias=proj_bias) for d in self.teacher_dims]
        )
        self.adapter = TeacherAdapter(self.K, student_dim)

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
        """Return [B, K] per-instance per-teacher (cos+SmoothL1) loss."""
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
            s_k = self.projectors[k](s_cls)                        # [B, D_k]
            s_k_n = self._ln(s_k)
            t_k_n = self._ln(t_k)

            cos_k = 1.0 - F.cosine_similarity(s_k_n, t_k_n, dim=-1)  # [B]
            sl1_k = F.smooth_l1_loss(
                s_k_n, t_k_n, reduction="none", beta=self.smooth_l1_beta
            ).mean(dim=-1)                                           # [B]
            per_teacher.append(self.lam_cos * cos_k + self.lam_l1 * sl1_k)

        return torch.stack(per_teacher, dim=1)                       # [B, K]

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(
        self,
        s_cls: torch.Tensor,
        teacher_cls_list: Sequence[torch.Tensor],
        warmup_uniform: bool = False,
        return_components: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[dict]]:
        """Compute the balanced multi-teacher distillation loss.

        Args:
            s_cls:             [B, D_s] student CLS token.
            teacher_cls_list:  list of K tensors [B, D_k] (typically with
                               teachers in eval()/no_grad).
            warmup_uniform:    if True, use mu = 1/K instead of the adapter.
                               Recommended for the first epoch.
            return_components: if True, also return a dict of components
                               for logging.

        Returns:
            loss:    scalar tensor.
            mu:      [B, K] adaptive weights actually used.
            L_per:   [B, K] raw per-teacher (cos+SmoothL1) losses
                     (BEFORE loss_norm), useful for logging.
            extra:   dict (or None) with logging-friendly tensors.
        """
        L_per = self._per_teacher_loss(s_cls, teacher_cls_list)       # [B, K]

        if self.loss_norm:
            with torch.no_grad():
                scale = L_per.mean(dim=0, keepdim=True).clamp_min(1e-6)  # [1, K]
            L_for_weight = L_per / scale
        else:
            L_for_weight = L_per

        if warmup_uniform:
            mu = torch.full_like(L_per, 1.0 / self.K)
        else:
            mu = self.adapter(s_cls)                                  # [B, K]

        loss = (mu * L_for_weight).sum(dim=1).mean()

        ent = None
        if self.ent_coef > 0 and not warmup_uniform:
            ent = -(mu.clamp_min(1e-8).log() * mu).sum(dim=1).mean()
            loss = loss - self.ent_coef * ent

        extra = None
        if return_components:
            extra = {
                "mu_mean": mu.detach().mean(dim=0),                   # [K]
                "L_per_mean": L_per.detach().mean(dim=0),             # [K]
                "entropy": (
                    ent.detach() if ent is not None
                    else torch.tensor(float("nan"), device=loss.device)
                ),
            }

        return loss, mu, L_per, extra

    # ------------------------------------------------------------------ #
    # convenience
    # ------------------------------------------------------------------ #
    def trainable_parameters(self) -> List[nn.Parameter]:
        """All parameters that should be added to the main optimizer."""
        return list(self.parameters())

    def param_groups(self, weight_decay: float = 0.05) -> List[dict]:
        """Return optimizer param-groups with adapter.beta/W in no-decay.

        The adapter latent vectors and projection W parameterize a softmax;
        decaying them biases ``mu`` toward 1/K artificially. Projectors are
        plain Linear layers and can be regularized normally.
        """
        no_decay, decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("adapter."):
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay,    "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
