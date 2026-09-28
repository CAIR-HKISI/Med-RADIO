"""
AdaLoss-style balancer for multi-teacher distillation.

Reference:
    Hu, Dey, Hebert, Bagnell. "Learning Anytime Predictions in Neural
    Networks via Adaptive Loss Balancing." AAAI 2019. (arXiv:1708.06832)

Original AdaLoss balances a main loss against several auxiliary losses
by w_i(t) = lambda / EMA(l_i(t)). It is implicitly minimizing the
geometric mean of all losses, which is invariant to per-loss scale --
exactly what we want when balancing K teachers whose feature/loss scales
may differ.

In the multi-teacher distillation setting here there is no
"main vs auxiliary" split: every teacher is symmetric. We therefore
treat each per-teacher loss l_k as a peer term and weight it with

    w_k(t) = lambda / EMA(l_k(t))

The per-teacher loss combines a fixed cosine + SmoothL1 (default
lam_cos=0.9, lam_l1=0.1) computed on ViT CLS tokens after a per-teacher
linear projection.

Total loss:
    L = sum_k w_k(t) * l_k(t)
      = sum_k lambda * l_k(t) / EMA(l_k(t))

Notes:
    * EMA is updated with the per-batch mean of l_k AFTER the forward,
      using a detached value (no gradient flow into the EMA buffers).
    * lambda is a global scale; in practice we keep weights normalized
      to sum to K (i.e. equivalent to sum-to-1 times K, matching an
      un-weighted sum's expected magnitude) when ``normalize=True``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaLossCLSBalancer(nn.Module):
    """AdaLoss-style multi-teacher CLS distillation balancer.

    Args:
        student_dim:    student CLS embed dim.
        teacher_dims:   list of teacher CLS embed dims (length K).
        lam_cos:        cosine loss weight inside each per-teacher loss.
        lam_l1:         smooth-L1 loss weight inside each per-teacher loss.
        ada_lambda:     global scale lambda in w_k = lambda / EMA(l_k).
                        Only meaningful when ``normalize=False``; ignored
                        otherwise.
        ema_momentum:   EMA momentum m, EMA <- m * EMA + (1 - m) * l_k.
                        Larger m -> slower adaptation. Default 0.99.
        ema_init:       initial EMA value (before any update). Acts as a
                        prior; 1.0 is a safe default after LayerNorm.
        warmup_steps:   number of steps during which weights are forced
                        uniform (1/K each, scaled like ``normalize``)
                        while EMAs are still being primed.
        normalize:      if True, rescale w so that sum_k w_k == K. This
                        keeps the total loss magnitude comparable to an
                        unweighted sum_k l_k regardless of EMA absolute
                        scale, and makes ``ada_lambda`` irrelevant.
        proj_bias:      bias in the per-teacher linear projector.
        smooth_l1_beta: beta of SmoothL1.
        eps:            numerical floor for EMA in the denominator.
    """

    def __init__(
        self,
        student_dim: int,
        teacher_dims: Sequence[int],
        lam_cos: float = 0.9,
        lam_l1: float = 0.1,
        ada_lambda: float = 1.0,
        ema_momentum: float = 0.99,
        ema_init: float = 1.0,
        warmup_steps: int = 300,
        normalize: bool = True,
        proj_bias: bool = False,
        smooth_l1_beta: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.K = len(teacher_dims)
        if self.K == 0:
            raise ValueError("teacher_dims must contain at least one teacher.")

        self.student_dim = student_dim
        self.teacher_dims = list(teacher_dims)
        self.lam_cos = float(lam_cos)
        self.lam_l1 = float(lam_l1)
        self.ada_lambda = float(ada_lambda)
        self.ema_momentum = float(ema_momentum)
        self.warmup_steps = int(warmup_steps)
        self.normalize = bool(normalize)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.eps = float(eps)

        # Per-teacher linear projector (student_dim -> teacher_dim_k).
        self.projectors = nn.ModuleList(
            [nn.Linear(student_dim, d, bias=proj_bias) for d in self.teacher_dims]
        )

        # Buffers (no gradients, follow .to(device) / state_dict).
        self.register_buffer(
            "loss_ema", torch.full((self.K,), float(ema_init)), persistent=True
        )
        self.register_buffer(
            "step", torch.zeros((), dtype=torch.long), persistent=True
        )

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

    @torch.no_grad()
    def _compute_weights(self, l_per: torch.Tensor) -> torch.Tensor:
        """Compute AdaLoss weights w_k from current EMA / warmup state."""
        if self.step.item() < self.warmup_steps:
            w = torch.full_like(self.loss_ema, 1.0 / self.K)
        else:
            w = self.ada_lambda / self.loss_ema.clamp_min(self.eps)

        if self.normalize:
            # rescale so that sum_k w_k == K -> total loss comparable to
            # an unweighted sum_k l_k.
            w = w * (self.K / w.sum().clamp_min(self.eps))

        return w  # [K], no grad

    @torch.no_grad()
    def _update_ema(self, l_per_detached: torch.Tensor) -> None:
        m = self.ema_momentum
        self.loss_ema.mul_(m).add_(l_per_detached, alpha=1.0 - m)
        self.step.add_(1)

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(
        self,
        s_cls: torch.Tensor,
        teacher_cls_list: Sequence[torch.Tensor],
        update_ema: bool = True,
        return_components: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[dict]]:
        """Compute the AdaLoss-balanced multi-teacher distillation loss.

        Args:
            s_cls:             [B, D_s] student CLS token.
            teacher_cls_list:  list of K tensors [B, D_k].
            update_ema:        update EMA buffers with the current batch
                               loss values. Set False at eval time.
            return_components: also return logging tensors.

        Returns:
            loss:    scalar tensor, sum_k w_k * l_k.
            w:       [K] weights actually used (no grad).
            l_per:   [K] raw per-teacher losses (with grad).
            extra:   dict (or None) with logging-friendly tensors.
        """
        l_per = self._per_teacher_loss(s_cls, teacher_cls_list)   # [K], with grad

        # Weights from current EMA state (no grad through w).
        w = self._compute_weights(l_per)

        loss = (w * l_per).sum()

        if update_ema:
            self._update_ema(l_per.detach())

        extra = None
        if return_components:
            extra = {
                "w": w.detach(),                     # [K]
                "loss_ema": self.loss_ema.detach().clone(),  # [K]
                "l_per": l_per.detach(),             # [K]
                "step": self.step.detach().clone(),
            }

        return loss, w, l_per, extra

    # ------------------------------------------------------------------ #
    # convenience
    # ------------------------------------------------------------------ #
    def trainable_parameters(self) -> List[nn.Parameter]:
        """Parameters that should be added to the main optimizer.

        Note: EMA buffers and ``step`` are non-trainable buffers and are
        intentionally excluded.
        """
        return list(self.parameters())

    def param_groups(self, weight_decay: float = 0.05) -> List[dict]:
        """Return optimizer param-groups.

        AdaLoss has no learnable balancing parameters (weights come from
        EMA buffers), so all trainable params here are projectors and can
        be regularized normally.
        """
        params = [p for p in self.parameters() if p.requires_grad]
        return [{"params": params, "weight_decay": weight_decay}]

    @torch.no_grad()
    def reset_state(self, ema_init: float = 1.0) -> None:
        """Reset EMA buffers and step counter (e.g. when restarting)."""
        self.loss_ema.fill_(float(ema_init))
        self.step.zero_()
