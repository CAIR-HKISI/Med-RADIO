"""
Stream-level multi-teacher loss balancers for the modality-stream
distillation setup used in this repo.

Unlike the K-feature balancers in this package
(``AMTMLCLSBalancer`` / ``AdaLossCLSBalancer`` / ``UncertaintyCLSBalancer``),
which assume every one of K teachers gives a feature for every input,
the trainer here pairs each image with a *single* teacher per stream
(modality_specific_<modality>, optional medical_general_<modality>,
optional imagenet). Per step the trainer ends up with a small dict

    stream_losses : Dict[str, Tensor]   # scalar tensor per active stream

and we want a balancer to combine them into one scalar.

Three balancers share this interface:

    UniformStreamBalancer       -- static yaml weights (exp1 all-ones, exp5
                                   LP-divergence-inverse).
    UncertaintyStreamBalancer   -- Kendall'18 learnable log-variance per stream.
    AdaLossStreamBalancer       -- AdaLoss (EMA-inverse) weights per stream.

All balancers register one slot per *stream name*. Streams not present in
a particular batch are simply skipped (no NaN, no ghost gradient, EMAs
not advanced).

Note on lam_cos / lam_l1: the trainer's ``compute_distillation_loss``
already produces a single scalar per stream (cosine *or* angle). We do
NOT recompose cos+SmoothL1 here. Those two hyperparameters appear in the
yaml only because the K-feature variants in this package use them.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn


# --------------------------------------------------------------------- #
# base
# --------------------------------------------------------------------- #
class StreamBalancer(nn.Module):
    """Common interface."""

    def __init__(self, stream_names: Sequence[str]):
        super().__init__()
        if len(stream_names) == 0:
            raise ValueError("stream_names must be non-empty.")
        # preserve order; used to map stream name -> slot index
        self.stream_names: List[str] = list(stream_names)
        self.name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self.stream_names)}

    # ------------------ helpers ------------------
    def _validate(self, losses: Mapping[str, torch.Tensor]) -> None:
        unknown = set(losses.keys()) - set(self.name_to_idx.keys())
        if unknown:
            raise KeyError(
                f"Unknown stream(s) {sorted(unknown)} not registered in balancer "
                f"(known: {self.stream_names})."
            )

    # ------------------ overrides ------------------
    def forward(
        self,
        losses: Mapping[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Combine a dict of scalar per-stream losses.

        Args:
            losses: ``{stream_name: scalar tensor (with grad)}``. May contain
                a subset of registered streams.

        Returns:
            (total_loss, weights_dict): ``total_loss`` is a scalar tensor;
            ``weights_dict[name]`` is the *effective* (no-grad) scalar weight
            actually applied to ``losses[name]`` this step (for logging).
        """
        raise NotImplementedError

    def param_groups(self, weight_decay: float = 0.05) -> List[dict]:
        """Return optimizer param-groups; balancing parameters in no-decay."""
        return []


# --------------------------------------------------------------------- #
# 1) Uniform / static (exp1 all-ones, exp5 divergence-inverse)
# --------------------------------------------------------------------- #
class UniformStreamBalancer(StreamBalancer):
    """Static per-stream scalar weights from the yaml.

    Args:
        stream_names: ordered list of registered stream names.
        weights:      ``{stream_name: float}``. Missing names default to 1.0.
    """

    def __init__(
        self,
        stream_names: Sequence[str],
        weights: Optional[Mapping[str, float]] = None,
    ):
        super().__init__(stream_names)
        weights = weights or {}
        # Register as a (non-learnable) buffer so DDP / .to(device) work.
        w = torch.tensor(
            [float(weights.get(n, 1.0)) for n in self.stream_names],
            dtype=torch.float32,
        )
        self.register_buffer("weights", w, persistent=True)

    def forward(self, losses):
        self._validate(losses)
        # zero of right dtype/device
        any_loss = next(iter(losses.values()))
        total = any_loss.new_zeros(())
        used = {}
        for name, val in losses.items():
            w = float(self.weights[self.name_to_idx[name]].item())
            total = total + w * val
            used[name] = w
        return total, used


# --------------------------------------------------------------------- #
# 2) Kendall'18 uncertainty
# --------------------------------------------------------------------- #
class UncertaintyStreamBalancer(StreamBalancer):
    """Per-stream learnable log-variance (sigma_k).

    Loss = sum_k [ 0.5 / sigma_k^2 * l_k + log(1 + sigma_k^2) ]

    Stable variant: ``log(1 + sigma^2)`` instead of ``log(sigma^2)``.

    Notes:
        * sigma_k is a single learnable parameter per stream; placed in a
          no-decay group via :meth:`param_groups`.
        * Streams missing from a step contribute nothing to the loss and
          their sigma still receives no gradient (correct behaviour).
    """

    def __init__(
        self,
        stream_names: Sequence[str],
        sigma_init: float = 1.0,
        sigma_min: float = 0.1,
    ):
        super().__init__(stream_names)
        if sigma_min <= 0:
            raise ValueError("sigma_min must be positive.")
        self.sigma_min = float(sigma_min)
        self.sigma = nn.Parameter(
            torch.full((len(self.stream_names),), float(sigma_init))
        )

    def _effective_sigma(self) -> torch.Tensor:
        # Floor the effective sigma so 0.5/sigma^2 cannot blow up to
        # infinity if the optimizer drives a sigma_k toward 0. Without
        # this guard a single bad batch can corrupt encoder weights to
        # NaN in a few steps.
        return self.sigma.abs().clamp(min=self.sigma_min)

    def forward(self, losses):
        self._validate(losses)
        any_loss = next(iter(losses.values()))
        total = any_loss.new_zeros(())
        used = {}
        sigma = self._effective_sigma()
        for name, val in losses.items():
            k = self.name_to_idx[name]
            s2 = sigma[k] ** 2
            term = 0.5 / s2 * val + torch.log(1.0 + s2)
            total = total + term
            used[name] = float((0.5 / s2).detach().item())
        return total, used

    def param_groups(self, weight_decay: float = 0.05):
        # All parameters here are sigma -> no decay.
        return [{"params": [self.sigma], "weight_decay": 0.0}]


# --------------------------------------------------------------------- #
# 3) AdaLoss (EMA-inverse)
# --------------------------------------------------------------------- #
class AdaLossStreamBalancer(StreamBalancer):
    """AdaLoss-style EMA balancing.

        w_k = lambda / EMA(l_k)

    With ``normalize=True`` (default) weights are rescaled per step so
    that the sum over *active* streams equals the active count, keeping
    the total loss magnitude comparable to an unweighted sum.

    EMAs:
        - Initialised to ``ema_init`` (1.0 by default; safe under
          LayerNorm + cosine ~ O(1)).
        - Only updated for streams that appear in the current batch.
        - For DDP, callers should pre-reduce per-stream losses across
          ranks before passing into ``forward(..., update_ema=True)`` so
          all ranks share the same EMA state.

    During warmup (first ``warmup_steps`` global steps) all weights are
    forced to 1.0 (or the active mean under ``normalize=True``), while
    EMAs are still being primed.
    """

    def __init__(
        self,
        stream_names: Sequence[str],
        ada_lambda: float = 1.0,
        ema_momentum: float = 0.99,
        ema_init: float = 1.0,
        warmup_steps: int = 300,
        normalize: bool = True,
        eps: float = 1e-6,
        weight_clip: float = 10.0,
    ):
        super().__init__(stream_names)
        self.ada_lambda = float(ada_lambda)
        self.ema_momentum = float(ema_momentum)
        self.warmup_steps = int(warmup_steps)
        self.normalize = bool(normalize)
        self.eps = float(eps)
        # Cap the per-stream weight to avoid one stream (whose EMA loss
        # collapses fast) absorbing all the gradient when normalize=True
        # rescales weights to sum to K. Without this cap, one batch of
        # K * single_stream_grad easily NaNs the encoder.
        self.weight_clip = float(weight_clip)

        K = len(self.stream_names)
        self.register_buffer(
            "loss_ema", torch.full((K,), float(ema_init)), persistent=True
        )
        self.register_buffer(
            "ever_seen", torch.zeros(K, dtype=torch.bool), persistent=True
        )
        self.register_buffer(
            "step", torch.zeros((), dtype=torch.long), persistent=True
        )

    # --------------- helpers ---------------
    @torch.no_grad()
    def _compute_weights(self, active_idx: List[int]) -> torch.Tensor:
        """Compute weights for the active streams only."""
        if self.step.item() < self.warmup_steps:
            w = torch.ones(len(active_idx), device=self.loss_ema.device)
        else:
            ema = self.loss_ema[active_idx].clamp_min(self.eps)
            w = self.ada_lambda / ema
            # Bound the inter-stream weight ratio so no single stream can
            # absorb K× the gradient via normalize=True rescaling.
            w = w.clamp(min=1.0 / self.weight_clip, max=self.weight_clip)
        if self.normalize:
            w = w * (len(active_idx) / w.sum().clamp_min(self.eps))
        return w

    @torch.no_grad()
    def _update_ema(
        self,
        active_idx: List[int],
        active_losses: torch.Tensor,
    ) -> None:
        m = self.ema_momentum
        # Drop non-finite observations so a single bad batch can't
        # permanently poison loss_ema with NaN/Inf.
        finite_mask = torch.isfinite(active_losses)
        # First time we see a stream, jump its EMA directly to the observed
        # value rather than blending with the prior; gives a more honest
        # starting point and removes warmup sensitivity to ema_init.
        for j, k in enumerate(active_idx):
            if not bool(finite_mask[j].item()):
                continue
            if not bool(self.ever_seen[k].item()):
                self.loss_ema[k] = active_losses[j]
                self.ever_seen[k] = True
            else:
                self.loss_ema[k] = m * self.loss_ema[k] + (1.0 - m) * active_losses[j]
        self.step.add_(1)

    # --------------- forward ---------------
    def forward(
        self,
        losses: Mapping[str, torch.Tensor],
        update_ema: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        self._validate(losses)

        # stable iteration order: by registered slot index
        active_pairs = sorted(
            ((self.name_to_idx[n], n, v) for n, v in losses.items()),
            key=lambda x: x[0],
        )
        active_idx = [k for k, _, _ in active_pairs]
        names = [n for _, n, _ in active_pairs]
        # detached copy for EMA
        det = torch.stack([v.detach() for _, _, v in active_pairs])

        w = self._compute_weights(active_idx)  # [n_active], no grad

        any_loss = next(iter(losses.values()))
        total = any_loss.new_zeros(())
        used = {}
        for j, (_, n, v) in enumerate(active_pairs):
            wj = float(w[j].item())
            total = total + wj * v
            used[n] = wj

        if update_ema:
            self._update_ema(active_idx, det.float())

        return total, used

    def param_groups(self, weight_decay: float = 0.05):
        # Buffers only -- nothing to give to the optimizer.
        return []


# --------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------- #
_REGISTRY = {
    "uniform":     UniformStreamBalancer,
    "uncertainty": UncertaintyStreamBalancer,
    "adaloss":     AdaLossStreamBalancer,
}


def available_stream_balancers() -> List[str]:
    return list(_REGISTRY.keys())


def build_stream_balancer(
    name: str,
    stream_names: Sequence[str],
    **kwargs,
) -> StreamBalancer:
    """Instantiate a stream balancer by name; unknown kwargs are dropped."""
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown stream balancer '{name}'. "
            f"Available: {available_stream_balancers()}"
        )
    cls = _REGISTRY[key]
    import inspect
    sig = inspect.signature(cls.__init__)
    accepted = {p for p in sig.parameters if p not in ("self", "stream_names")}
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return cls(stream_names=list(stream_names), **filtered)


# --------------------------------------------------------------------- #
# helper: derive streams + static weights from the trainer's
# (teacher_configs, teacher_weights) shape.
# --------------------------------------------------------------------- #
def infer_streams_from_teachers(
    teacher_configs: Mapping[str, object],
    teacher_weights: Mapping[str, object],
    has_imagenet: bool,
    has_medical_general: bool,
) -> Tuple[List[str], Dict[str, float]]:
    """Reproduce the stream-name registry used by ``DistillationTrainer``.

    Returns:
        (stream_names, static_weights):
            * ``stream_names`` -- ordered list of stream keys.
            * ``static_weights`` -- ``{stream_key: float}`` populated from
              the yaml's per-modality weight entries (defaulting to 1.0).
    """
    stream_names: List[str] = []
    static_weights: Dict[str, float] = {}

    if has_imagenet:
        stream_names.append("imagenet")
        static_weights["imagenet"] = float(teacher_weights.get("imagenet_weight", 1.0))

    if has_medical_general:
        for mod, w in (teacher_weights.get("medical_general_weights", {}) or {}).items():
            key = f"medical_general_{mod}"
            stream_names.append(key)
            static_weights[key] = float(w)

    specific_weights = teacher_weights.get("medical_specific_weights", {}) or {}
    for tcfg in (teacher_configs.get("medical_specific", []) or []):
        mod = tcfg.get("modality") if isinstance(tcfg, dict) else None
        if mod is None:
            continue
        key = f"medical_specific_{mod}"
        stream_names.append(key)
        static_weights[key] = float(specific_weights.get(mod, 1.0))

    return stream_names, static_weights

