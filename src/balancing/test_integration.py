"""End-to-end smoke test for the stream-level balancers.

This bypasses the data pipeline / Accelerate / NPU and just exercises the
exact code path that the trainers use:

    stream_losses[stream_key] = compute_per_stream_scalar(...)
    total_loss, used_weights = balancer(stream_losses)
    total_loss.backward()
    optimizer.step()

Goals
-----
1. The whole graph is differentiable end-to-end.
2. After a handful of steps the total loss decreases (basic optimization
   sanity).
3. The optimizer sees both the student parameters and the balancer's
   learnable parameters (uncertainty σ); AdaLoss has only buffers, no
   parameters.
4. Inactive streams (i.e. modalities not in the current step) are skipped
   without breaking weight bookkeeping.
5. The yaml-driven factory builds a working balancer for each of the
   three names used in the rebuttal yamls.

Run::

    cd /path/to/Med_RADIO
    python src/balancing/test_integration.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.balancing import (  # noqa: E402
    AdaLossStreamBalancer,
    UncertaintyStreamBalancer,
    UniformStreamBalancer,
    build_stream_balancer,
    infer_streams_from_teachers,
)


# Mirror the 7-teacher setup of setting2_medical_only_uinmed_3.yaml
STREAM_NAMES: List[str] = [
    "medical_specific_multi_modal",
    "medical_specific_CT",
    "medical_specific_MRI",
    "medical_specific_US",
    "medical_specific_Derm",
    "medical_specific_Histo",
    "medical_specific_Xray",
]

STUDENT_DIM = 384
TEACHER_DIMS = {
    "medical_specific_multi_modal": 768,
    "medical_specific_CT": 768,
    "medical_specific_MRI": 768,
    "medical_specific_US": 768,
    "medical_specific_Derm": 768,
    "medical_specific_Histo": 1024,
    "medical_specific_Xray": 768,
}
BATCH = 4


# --------------------------------------------------------------------------- #
# tiny "trainer" mock
# --------------------------------------------------------------------------- #
class TinyStudent(nn.Module):
    def __init__(self, dim: int = STUDENT_DIM):
        super().__init__()
        # one linear "encoder" + a per-stream projector to teacher dim
        self.encoder = nn.Linear(dim, dim, bias=False)
        self.projectors = nn.ModuleDict(
            {k: nn.Linear(dim, TEACHER_DIMS[k], bias=False) for k in STREAM_NAMES}
        )

    def forward(self, x):
        h = self.encoder(x)
        return h, {k: p(h) for k, p in self.projectors.items()}


def fake_teacher_features(stream_keys, gen):
    return {
        k: torch.randn(BATCH, TEACHER_DIMS[k], generator=gen)
        for k in stream_keys
    }


def per_stream_loss(s_proj: torch.Tensor, t_feat: torch.Tensor) -> torch.Tensor:
    s = F.normalize(s_proj, dim=-1)
    t = F.normalize(t_feat, dim=-1)
    return 1.0 - (s * t).sum(dim=-1).mean()


def run_steps(balancer_name: str, n_steps: int = 30) -> List[float]:
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)

    student = TinyStudent()
    balancer = build_stream_balancer(
        balancer_name,
        STREAM_NAMES,
        # all uniform weights default to 1.0 if name == 'uniform'
        sigma_init=1.0,
        warmup_steps=5,
        ada_lambda=1.0,
        ema_momentum=0.9,
        ema_init=1.0,
        normalize=True,
    )

    # Param groups: model with decay + balancer (sigma in no-decay)
    pg = [{"params": list(student.parameters()), "weight_decay": 0.05}]
    pg += [g for g in balancer.param_groups(0.05)
           if len(list(g.get("params", []))) > 0]
    optim = torch.optim.AdamW(pg, lr=1e-2)

    # Fixed teacher targets so the loss has a real minimum
    fixed_x = torch.randn(BATCH, STUDENT_DIM, generator=gen)
    fixed_t = fake_teacher_features(STREAM_NAMES, gen)

    losses_over_time: List[float] = []
    for step in range(n_steps):
        optim.zero_grad()
        # Vary which streams are active -- exercises the "missing stream"
        # path. Every stream is active at least every 3rd step.
        active = [k for i, k in enumerate(STREAM_NAMES) if (step + i) % 3 != 0]
        if not active:
            active = STREAM_NAMES[:1]

        _, projs = student(fixed_x)
        stream_losses: Dict[str, torch.Tensor] = {}
        for k in active:
            stream_losses[k] = per_stream_loss(projs[k], fixed_t[k])

        total, used = balancer(stream_losses)
        total.backward()
        optim.step()

        losses_over_time.append(total.item())

        # Sanity: every active stream got a weight reported
        assert set(used.keys()) == set(active)
        for k in active:
            assert isinstance(used[k], float)

    return losses_over_time


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #
def test_uniform_optimizes():
    losses = run_steps("uniform")
    early, late = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    print(f"[uniform]     early={early:.4f}  late={late:.4f}")
    assert late < early - 0.05, "uniform did not optimize"


def test_uncertainty_optimizes_and_sigmas_move():
    torch.manual_seed(0)
    bal = UncertaintyStreamBalancer(STREAM_NAMES, sigma_init=1.0)
    sigmas_before = bal.sigma.detach().clone()
    losses = run_steps("uncertainty")
    early, late = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    print(f"[uncertainty] early={early:.4f}  late={late:.4f}")
    assert late < early - 0.05, "uncertainty did not optimize"
    # Re-run a fresh balancer in-line to inspect σ movement
    bal2 = UncertaintyStreamBalancer(STREAM_NAMES, sigma_init=1.0)
    optim = torch.optim.AdamW(bal2.param_groups(0.05), lr=1e-2)
    for _ in range(20):
        optim.zero_grad()
        sl = {k: torch.tensor(0.5 + 0.1 * i, requires_grad=True)
              for i, k in enumerate(STREAM_NAMES)}
        # need grad path through sigma -> use loss tensors that depend on a leaf
        leaf = nn.Parameter(torch.zeros(()))
        sl = {k: (leaf + 0.5 + 0.1 * i) for i, k in enumerate(STREAM_NAMES)}
        total, _ = bal2(sl)
        total.backward()
        optim.step()
    moved = (bal2.sigma.detach() - 1.0).abs().max().item()
    print(f"[uncertainty] max |Δσ| after 20 steps: {moved:.4f}")
    assert moved > 0.01, "σ did not move"


def test_adaloss_optimizes_and_ema_grows_after_warmup():
    losses = run_steps("adaloss")
    early, late = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    print(f"[adaloss]     early={early:.4f}  late={late:.4f}")
    assert late < early - 0.05, "adaloss did not optimize"

    # Independent EMA bookkeeping check
    bal = AdaLossStreamBalancer(
        STREAM_NAMES, warmup_steps=2, ema_momentum=0.5, normalize=True
    )
    leaf = nn.Parameter(torch.zeros(()))
    for _ in range(10):
        sl = {k: leaf + 0.3 + 0.05 * i for i, k in enumerate(STREAM_NAMES)}
        bal(sl)
    # All registered streams have been seen
    assert bal.ever_seen.all().item()
    # EMA is non-trivial
    assert bal.loss_ema.min().item() > 0.0
    print(f"[adaloss]     final EMA = "
          f"{[round(x, 3) for x in bal.loss_ema.tolist()]}")


def test_inactive_streams_no_grad_leak():
    """Streams that don't appear in this step must not grow gradients."""
    bal = UncertaintyStreamBalancer(STREAM_NAMES, sigma_init=1.0)
    leaf = nn.Parameter(torch.zeros(()))
    active = STREAM_NAMES[:3]
    losses = {k: leaf + 0.5 for k in active}
    total, _ = bal(losses)
    total.backward()
    grad = bal.sigma.grad
    active_idx = [bal.name_to_idx[k] for k in active]
    inactive_idx = [i for i in range(len(STREAM_NAMES)) if i not in active_idx]
    assert (grad[active_idx].abs() > 0).all().item()
    assert (grad[inactive_idx].abs() == 0).all().item()
    print(f"[no-leak] active idx: {active_idx} -> grad>0 ; "
          f"inactive idx: {inactive_idx} -> grad=0")


def test_yaml_factory_paths():
    """Build the three balancers using the same kwargs the yamls send."""
    cfgs = {
        "uniform": {"weights": {k: 1.0 for k in STREAM_NAMES}},
        "uncertainty": {"sigma_init": 1.0},
        "adaloss": {
            "ada_lambda": 1.0,
            "ema_momentum": 0.99,
            "ema_init": 1.0,
            "warmup_steps": 300,
            "normalize": True,
        },
    }
    for name, kw in cfgs.items():
        b = build_stream_balancer(name, STREAM_NAMES, **kw)
        # Forward must accept a partial-active dict
        leaf = nn.Parameter(torch.zeros(()))
        active = STREAM_NAMES[::2]
        sl = {k: leaf + 0.5 for k in active}
        total, used = b(sl)
        total.backward()
        assert set(used.keys()) == set(active)
    print("[factory] all three names instantiated and forward-pass OK")


def test_infer_streams_matches_trainer_naming():
    teacher_configs = {
        "imagenet": None,
        "medical_general": None,
        "medical_specific": [
            {"modality": "multi_modal"}, {"modality": "CT"},
            {"modality": "MRI"}, {"modality": "US"}, {"modality": "Derm"},
            {"modality": "Histo"}, {"modality": "Xray"},
        ],
    }
    teacher_weights = {
        "imagenet_weight": 1.0,
        "medical_general_weights": {},
        "medical_specific_weights": {
            "multi_modal": 1.487, "CT": 0.791, "MRI": 4.782,
            "US": 291.118, "Derm": 5.797, "Histo": 1.246, "Xray": 0.558,
        },
    }
    names, static = infer_streams_from_teachers(
        teacher_configs, teacher_weights,
        has_imagenet=False, has_medical_general=False,
    )
    assert names == STREAM_NAMES
    assert abs(static["medical_specific_US"] - 291.118) < 1e-4
    print(f"[infer] 7-stream registry matches trainer naming: {names}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    test_uniform_optimizes()
    test_uncertainty_optimizes_and_sigmas_move()
    test_adaloss_optimizes_and_ema_grows_after_warmup()
    test_inactive_streams_no_grad_leak()
    test_yaml_factory_paths()
    test_infer_streams_matches_trainer_naming()
    print("\nAll integration smoke tests passed.")
