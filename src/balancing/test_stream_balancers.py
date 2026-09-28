"""Sanity tests for the stream-level multi-teacher balancers."""

import sys
from pathlib import Path

import torch
import torch.nn as nn

# Allow `python src/balancing/test_stream_balancers.py` from repo root
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.balancing import (
    UniformStreamBalancer,
    UncertaintyStreamBalancer,
    AdaLossStreamBalancer,
    build_stream_balancer,
    infer_streams_from_teachers,
)


STREAMS = [
    "imagenet",
    "medical_general_CT",
    "medical_general_MRI",
    "medical_general_US",
    "medical_specific_CT",
    "medical_specific_MRI",
    "medical_specific_Histo",
    "medical_specific_Fundus",
    "medical_specific_Xray",
]


def _fake_losses(active_keys):
    """Build a dict {key: scalar tensor with grad} on a dummy parameter."""
    p = nn.Parameter(torch.randn(4))
    out = {}
    for i, k in enumerate(active_keys):
        # Different magnitudes so adaloss / uncertainty actually rescale
        out[k] = ((p ** 2).sum() + 0.1 * i + 0.5)
    return out, p


def test_uniform_default_weights():
    weights = {k: 1.0 for k in STREAMS}
    weights["imagenet"] = 0.5
    weights["medical_specific_CT"] = 2.0
    bal = UniformStreamBalancer(STREAMS, weights=weights)

    losses, p = _fake_losses(["imagenet", "medical_specific_CT", "medical_general_MRI"])
    total, used = bal(losses)

    assert total.requires_grad
    # Backward produces a grad on the underlying parameter
    total.backward()
    assert p.grad is not None and p.grad.abs().sum() > 0
    # Used weights match yaml values
    assert used["imagenet"] == 0.5
    assert used["medical_specific_CT"] == 2.0
    assert used["medical_general_MRI"] == 1.0
    print("[uniform] ok ->", {k: round(v, 3) for k, v in used.items()})


def test_uncertainty_grad():
    bal = UncertaintyStreamBalancer(STREAMS, sigma_init=1.0)
    losses, p = _fake_losses(STREAMS[:5])
    total, used = bal(losses)
    total.backward()
    # All five participating sigmas receive a gradient; the others do not
    grad = bal.sigma.grad
    assert grad is not None
    active = [bal.name_to_idx[k] for k in losses.keys()]
    inactive = [i for i in range(len(STREAMS)) if i not in active]
    assert (grad[active].abs() > 0).all()
    assert (grad[inactive].abs() == 0).all()
    print("[uncertainty] ok grads on", len(active), "active sigmas")
    # param_groups places sigma in no-decay
    pg = bal.param_groups(weight_decay=0.05)
    assert any(g["weight_decay"] == 0.0 for g in pg)
    print("[uncertainty] param_groups ok")


def test_adaloss_warmup_and_ema():
    bal = AdaLossStreamBalancer(
        STREAMS,
        warmup_steps=3,
        ema_momentum=0.9,
        normalize=True,
    )
    # During warmup: weights ~ uniform (sum = active_count)
    for step in range(3):
        losses, _ = _fake_losses(STREAMS[:4])
        _, used = bal(losses)
        s = sum(used.values())
        assert abs(s - len(used)) < 1e-5, f"step {step} sum {s}"
    # After warmup: weight is inversely proportional to EMA loss
    losses, _ = _fake_losses(STREAMS[:4])
    _, used = bal(losses)
    s = sum(used.values())
    assert abs(s - len(used)) < 1e-3
    print("[adaloss] warmup ok, post-warmup weights:",
          {k: round(v, 3) for k, v in used.items()})
    # EMA buffer for inactive streams is unchanged
    inactive_idx = [bal.name_to_idx[k] for k in STREAMS[4:]]
    assert (bal.ever_seen[inactive_idx] == False).all()
    print("[adaloss] inactive streams left untouched")


def test_factory():
    for name in ["uniform", "uncertainty", "adaloss"]:
        b = build_stream_balancer(name, STREAMS, warmup_steps=2, sigma_init=1.0,
                                  weights={k: 1.0 for k in STREAMS})
        assert b is not None
    print("[factory] ok")


def test_infer_streams_from_teachers():
    teacher_configs = {
        "imagenet": {"target": "X"},
        "medical_general": {"target": "Y"},
        "medical_specific": [
            {"modality": "CT",     "target": "T1"},
            {"modality": "MRI",    "target": "T2"},
            {"modality": "Xray",   "target": "T3"},
        ],
    }
    teacher_weights = {
        "imagenet_weight": 0.5,
        "medical_general_weights": {"CT": 1.2, "MRI": 0.8},
        "medical_specific_weights": {"CT": 2.0, "MRI": 1.0, "Xray": 5.0},
    }
    names, static = infer_streams_from_teachers(
        teacher_configs, teacher_weights,
        has_imagenet=True, has_medical_general=True,
    )
    assert names == [
        "imagenet",
        "medical_general_CT", "medical_general_MRI",
        "medical_specific_CT", "medical_specific_MRI", "medical_specific_Xray",
    ]
    assert static["imagenet"] == 0.5
    assert static["medical_specific_Xray"] == 5.0
    print("[infer] ok ->", names)


if __name__ == "__main__":
    test_uniform_default_weights()
    test_uncertainty_grad()
    test_adaloss_warmup_and_ema()
    test_factory()
    test_infer_streams_from_teachers()
    print("\nAll stream-balancer tests passed.")
