"""Factory for the multi-teacher CLS-token balancers.

Use ``build_balancer(name, ...)`` to instantiate one of the three
balancers from a config dict / argparse namespace, and use
``balancer.param_groups(weight_decay=...)`` when constructing the
optimizer to make sure adapter latent vectors / log-variance scalars are
NOT weight-decayed.

Example:
    student_dim = 384
    teacher_dims = [768, 512, 512, 768, 1024, 1024, 2048]

    bal = build_balancer(
        "amtml",
        student_dim=student_dim,
        teacher_dims=teacher_dims,
    )

    optim = torch.optim.AdamW(
        [{"params": student.parameters(), "weight_decay": 0.05},
         *bal.param_groups(weight_decay=0.05)],
        lr=1e-4,
    )
"""

from __future__ import annotations

from typing import Any, Sequence

import torch.nn as nn

from .amtml_balancer import AMTMLCLSBalancer
from .adaloss_balancer import AdaLossCLSBalancer
from .uncertainty_balancer import UncertaintyCLSBalancer


_REGISTRY = {
    "amtml":       AMTMLCLSBalancer,
    "adaloss":     AdaLossCLSBalancer,
    "uncertainty": UncertaintyCLSBalancer,
}


def available_balancers() -> list:
    return list(_REGISTRY.keys())


def build_balancer(
    name: str,
    student_dim: int,
    teacher_dims: Sequence[int],
    **kwargs: Any,
) -> nn.Module:
    """Instantiate a balancer by name.

    Args:
        name:         one of ``available_balancers()``.
        student_dim:  student CLS embed dim.
        teacher_dims: list of K teacher CLS embed dims.
        **kwargs:     forwarded to the balancer constructor; unknown keys
                      are filtered out so a single shared config dict can
                      be passed to any balancer.
    """
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown balancer '{name}'. Available: {available_balancers()}"
        )

    cls = _REGISTRY[key]

    # Filter kwargs so callers can pass a single shared dict.
    import inspect
    sig = inspect.signature(cls.__init__)
    accepted = {p for p in sig.parameters if p != "self"}
    filtered = {k: v for k, v in kwargs.items() if k in accepted}

    return cls(student_dim=student_dim, teacher_dims=list(teacher_dims), **filtered)
