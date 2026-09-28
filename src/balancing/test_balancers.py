"""
Smoke / sanity tests for the three multi-teacher CLS-token balancers:

    - AMTMLCLSBalancer        (instance-level adaptive weights, AMTML-KD)
    - AdaLossCLSBalancer      (EMA-based AdaLoss style)
    - UncertaintyCLSBalancer  (Kendall-style learnable uncertainty)

Run:
    python -m src.balancing.test_balancers
or
    pytest src/balancing/test_balancers.py -q
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.balancing import (
    AMTMLCLSBalancer,
    AdaLossCLSBalancer,
    UncertaintyCLSBalancer,
    build_balancer,
    available_balancers,
)


# --------------------------------------------------------------------- #
# target scenario: 7 medical-encoder teachers (heterogeneous CLS dims).
# Dims roughly mirror common medical / vision foundation encoders:
#   BiomedCLIP-B(768), MedCLIP(512), PubMedCLIP(512), RAD-DINO(768),
#   DINOv2-L(1024), CLIP-L/14(1024), RadImageNet-R50(2048).
# --------------------------------------------------------------------- #
MED_TEACHER_DIMS = (768, 512, 512, 768, 1024, 1024, 2048)
STUDENT_DIM = 384


# --------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------- #
def make_dummy_batch(
    batch_size: int = 8,
    student_dim: int = STUDENT_DIM,
    teacher_dims=MED_TEACHER_DIMS,
    device: str = "cpu",
    seed: int = 0,
):
    g = torch.Generator(device=device).manual_seed(seed)
    s_cls = torch.randn(batch_size, student_dim, generator=g, device=device)
    teacher_cls = [
        torch.randn(batch_size, d, generator=g, device=device) for d in teacher_dims
    ]
    return s_cls, teacher_cls


def make_balancer(name: str, student_dim: int, teacher_dims):
    # Use the factory so we exercise it too.
    if name == "adaloss":
        return build_balancer(
            name, student_dim=student_dim, teacher_dims=teacher_dims,
            warmup_steps=2,  # keep tests fast
        )
    return build_balancer(
        name, student_dim=student_dim, teacher_dims=teacher_dims,
    )


BALANCER_NAMES = ["amtml", "adaloss", "uncertainty"]
assert set(BALANCER_NAMES) == set(available_balancers())


# --------------------------------------------------------------------- #
# basic checks
# --------------------------------------------------------------------- #
def test_forward_shape_and_finite():
    student_dim, teacher_dims = STUDENT_DIM, MED_TEACHER_DIMS
    s_cls, teacher_cls = make_dummy_batch(
        batch_size=8, student_dim=student_dim, teacher_dims=teacher_dims
    )

    print(f"\n[setup] {len(teacher_dims)} medical teachers, dims={teacher_dims}")

    for name in BALANCER_NAMES:
        bal = make_balancer(name, student_dim, teacher_dims)
        loss, w, l_per, extra = bal(s_cls, teacher_cls, return_components=True)

        assert loss.dim() == 0, f"[{name}] loss must be scalar"
        assert torch.isfinite(loss), f"[{name}] loss not finite: {loss}"
        assert l_per.shape[-1] == len(teacher_dims), f"[{name}] l_per shape"
        # mu / w shape sanity
        assert w.shape[-1] == len(teacher_dims), f"[{name}] w/mu shape"
        # extra dict populated
        assert extra is not None and len(extra) > 0, f"[{name}] extra empty"

        # AMTML returns mu in [B, K]; AdaLoss / Uncertainty return w in [K].
        # Reduce to a 1-D weight vector for logging.
        w_log = w.mean(dim=0) if w.dim() == 2 else w
        print(
            f"[{name}] forward OK  loss={loss.item():.4f}  "
            f"w(first3)={[round(x, 3) for x in w_log[:3].tolist()]}"
        )


def test_amtml_mu_is_simplex():
    student_dim, teacher_dims = STUDENT_DIM, MED_TEACHER_DIMS
    K = len(teacher_dims)
    s_cls, teacher_cls = make_dummy_batch(
        batch_size=4, student_dim=student_dim, teacher_dims=teacher_dims
    )
    bal = AMTMLCLSBalancer(student_dim=student_dim, teacher_dims=teacher_dims)
    _, mu, _, _ = bal(s_cls, teacher_cls)
    assert mu.shape == (4, K), f"expected mu shape (4,{K}), got {tuple(mu.shape)}"
    sums = mu.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), \
        f"AMTML mu rows must sum to 1, got {sums}"
    assert (mu >= 0).all() and (mu <= 1).all(), "AMTML mu must be in [0,1]"
    print(f"[amtml] mu is a valid simplex per row over K={K} teachers")


def test_adaloss_normalize_sum_to_K():
    student_dim, teacher_dims = STUDENT_DIM, MED_TEACHER_DIMS
    K = len(teacher_dims)
    s_cls, teacher_cls = make_dummy_batch(
        batch_size=4, student_dim=student_dim, teacher_dims=teacher_dims
    )
    bal = AdaLossCLSBalancer(
        student_dim=student_dim,
        teacher_dims=teacher_dims,
        normalize=True,
        warmup_steps=0,  # skip warmup
    )
    # prime EMAs to strictly increasing values -> weights strictly decreasing.
    primed = torch.linspace(0.1, 4.0, K)
    bal.loss_ema.copy_(primed)
    bal.step.fill_(100)

    _, w, _, _ = bal(s_cls, teacher_cls, update_ema=False)
    assert math.isclose(w.sum().item(), K, rel_tol=1e-5), \
        f"AdaLoss normalized weights should sum to K={K}, got {w.sum().item()}"
    # smaller EMA -> larger weight, monotone over all K teachers
    diffs = w[1:] - w[:-1]
    assert (diffs < 0).all(), f"AdaLoss weights should be monotone-decreasing, got {w.tolist()}"
    print(
        f"[adaloss] K={K} normalized weights="
        f"{[round(x, 3) for x in w.tolist()]}, sum={w.sum().item():.4f}"
    )


def test_adaloss_ema_updates():
    student_dim, teacher_dims = STUDENT_DIM, MED_TEACHER_DIMS
    s_cls, teacher_cls = make_dummy_batch(
        batch_size=4, student_dim=student_dim, teacher_dims=teacher_dims
    )
    bal = AdaLossCLSBalancer(
        student_dim=student_dim, teacher_dims=teacher_dims, warmup_steps=0
    )
    ema_before = bal.loss_ema.clone()
    step_before = bal.step.clone()
    bal(s_cls, teacher_cls, update_ema=True)
    assert (bal.step == step_before + 1).all(), "step must advance by 1"
    assert not torch.allclose(bal.loss_ema, ema_before), \
        "loss_ema must change after update_ema=True"

    # update_ema=False keeps things frozen
    ema_now = bal.loss_ema.clone()
    step_now = bal.step.clone()
    bal(s_cls, teacher_cls, update_ema=False)
    assert torch.equal(bal.loss_ema, ema_now), "EMA must NOT change when frozen"
    assert torch.equal(bal.step, step_now), "step must NOT change when frozen"
    print("[adaloss] EMA / step bookkeeping OK")


def test_uncertainty_params_receive_grad():
    student_dim, teacher_dims = STUDENT_DIM, MED_TEACHER_DIMS
    K = len(teacher_dims)
    s_cls, teacher_cls = make_dummy_batch(
        batch_size=4, student_dim=student_dim, teacher_dims=teacher_dims
    )
    bal = UncertaintyCLSBalancer(
        student_dim=student_dim, teacher_dims=teacher_dims
    )
    loss, _, _, _ = bal(s_cls, teacher_cls)
    loss.backward()
    g = bal.awl.params.grad
    assert g is not None and g.shape == (K,), f"sigma grad shape {g.shape}"
    assert torch.isfinite(g).all() and (g.abs().sum() > 0), \
        f"uncertainty params must receive non-zero finite grad, got {g}"
    print(f"[uncertainty] K={K} sigma grad ok: {[round(x, 4) for x in g.tolist()]}")


def test_param_groups_separate_no_decay():
    """Verify adapter.beta/W and awl.params land in the wd=0 group."""
    student_dim, teacher_dims = STUDENT_DIM, MED_TEACHER_DIMS

    expected_no_decay = {
        "amtml":       {"adapter.beta", "adapter.W"},
        "adaloss":     set(),                       # no learnable balancing params
        "uncertainty": {"awl.params"},
    }

    for name in BALANCER_NAMES:
        bal = make_balancer(name, student_dim, teacher_dims)
        groups = bal.param_groups(weight_decay=0.05)

        # 1) every trainable parameter is covered exactly once
        all_params = [p for p in bal.parameters() if p.requires_grad]
        seen = []
        for g in groups:
            seen.extend(g["params"])
        assert len(seen) == len(all_params), \
            f"[{name}] param_groups missed/duplicated parameters"

        # 2) the wd=0 group contains exactly the expected params (by id)
        no_decay_ids = set()
        for g in groups:
            if g["weight_decay"] == 0.0:
                no_decay_ids.update(id(p) for p in g["params"])

        expected_ids = {
            id(p) for n, p in bal.named_parameters() if n in expected_no_decay[name]
        }
        assert no_decay_ids == expected_ids, (
            f"[{name}] no-decay group mismatch: "
            f"got ids={no_decay_ids}, expected for {expected_no_decay[name]}"
        )
        print(f"[{name}] param_groups OK  no_decay={sorted(expected_no_decay[name])}")


# --------------------------------------------------------------------- #
# end-to-end: a few optimization steps with a tiny student
# --------------------------------------------------------------------- #
class TinyStudent(nn.Module):
    def __init__(self, in_dim: int = 64, out_dim: int = 384):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.proj(x)


def _train_steps(name: str, n_steps: int = 30, device: str = "cpu") -> float:
    torch.manual_seed(42)
    in_dim, student_dim = 64, STUDENT_DIM
    teacher_dims = MED_TEACHER_DIMS

    student = TinyStudent(in_dim, student_dim).to(device)
    bal = make_balancer(name, student_dim, teacher_dims).to(device)

    # Use param_groups so wd=0.05 is realistic; adapter.beta/W and
    # awl.params automatically land in the no-decay group.
    optim = torch.optim.AdamW(
        [
            {"params": student.parameters(), "weight_decay": 0.05},
            *bal.param_groups(weight_decay=0.05),
        ],
        lr=1e-3,
    )

    # fixed inputs and fixed teacher targets -> the loss should monotonically
    # trend down on average.
    x = torch.randn(16, in_dim, device=device)
    teacher_cls = [torch.randn(16, d, device=device) for d in teacher_dims]

    raw_first, raw_last = None, None
    losses = []
    for step in range(n_steps):
        s_cls = student(x)
        warmup_kwargs = {"warmup_uniform": False} if name == "amtml" else {}
        loss, _, l_per, _ = bal(s_cls, teacher_cls, **warmup_kwargs)
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(loss.detach().item())
        # Track the raw (un-balanced, un-normalized) per-teacher loss mean
        # to show real progress; AMTML's `loss` may stay near 1 by design.
        raw = l_per.detach().mean().item()
        if step == 0:
            raw_first = raw
        raw_last = raw

    print(
        f"[{name}] balanced loss: {losses[0]:.4f} -> {losses[-1]:.4f}   "
        f"raw L_per mean: {raw_first:.4f} -> {raw_last:.4f}"
    )
    return raw_last - raw_first


def test_end_to_end_loss_decreases():
    for name in BALANCER_NAMES:
        delta = _train_steps(name, n_steps=40)
        assert delta < 0, (
            f"[{name}] raw L_per did not decrease over 40 steps "
            f"(delta={delta:.4f}); something is broken."
        )
    print("end-to-end optimization OK for all balancers")


# --------------------------------------------------------------------- #
# manual entry point
# --------------------------------------------------------------------- #
def _run_all():
    test_forward_shape_and_finite()
    test_amtml_mu_is_simplex()
    test_adaloss_normalize_sum_to_K()
    test_adaloss_ema_updates()
    test_uncertainty_params_receive_grad()
    test_param_groups_separate_no_decay()
    test_end_to_end_loss_decreases()
    print("\nAll balancer tests passed.")


if __name__ == "__main__":
    _run_all()

