"""Yaml-level pre-flight checks for the four balancing experiment configs.

Loads each experiment yaml the way `scripts/train_v1.py` /
`scripts/train_new_offline.py` do and verifies:

  * The yaml parses and includes a `loss.balancer` block (or correctly
    falls back to legacy uniform).
  * `infer_streams_from_teachers` returns a non-empty stream registry that
    matches the trainer's naming convention.
  * `build_stream_balancer` instantiates without error using the kwargs
    actually present in the yaml.
  * For uniform: every yaml `weight:` entry is reflected in `static_weights`.
  * For uncertainty / adaloss: balancer has the expected param/buffer
    shapes (one slot per registered stream).

This script does NOT touch teacher / student modules and does NOT require
NPU / multi-GPU.

Run::

    cd /path/to/Med_RADIO
    python src/balancing/test_yaml_configs.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.balancing import (  # noqa: E402
    AdaLossStreamBalancer,
    UncertaintyStreamBalancer,
    UniformStreamBalancer,
    build_stream_balancer,
    infer_streams_from_teachers,
)


# ---------------------------------------------------------------------------- #
# the four production yamls + their expected balancer name
# ---------------------------------------------------------------------------- #
EXPERIMENT_YAMLS: List[Tuple[str, str, str]] = [
    # (yaml_path, expected_balancer, mode)
    ("configs/experiment/setting2_balance_exp1_uniform.yaml",     "uniform",     "online"),
    ("configs/experiment/setting2_balance_exp2_uncertainty.yaml", "uncertainty", "online"),
    ("configs/experiment/setting2_balance_exp3_adaloss.yaml",     "adaloss",     "online"),
    ("configs/experiment/setting2_balance_exp5_offline.yaml",     "uniform",     "offline"),
    # exp5 online is the legacy yaml; should still work via uniform fallback
    ("configs/experiment/setting2_medical_only_uinmed_3.yaml",    "uniform",     "online"),
]


def _load_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _build_teacher_weights(cfg: dict) -> dict:
    return {
        "imagenet_weight": cfg.get("imagenet_teacher", {}).get("weight", 1.0)
            if "imagenet_teacher" in cfg else 1.0,
        "medical_general_weights": (
            cfg.get("medical_general_teacher", {}).get("weights", {}) or {}
        ),
        "medical_specific_weights": {
            tc["modality"]: tc.get("weight", 1.0)
            for tc in (cfg.get("medical_specific_teachers") or [])
            if "modality" in tc
        },
    }


def _build_teacher_configs(cfg: dict) -> dict:
    return {
        "imagenet": cfg.get("imagenet_teacher"),
        "medical_general": cfg.get("medical_general_teacher"),
        "medical_specific": cfg.get("medical_specific_teachers") or [],
    }


def _check_one_yaml(rel_path: str, expected_name: str, mode: str) -> None:
    path = ROOT / rel_path
    print(f"\n--- {rel_path} ({mode}) ---")
    cfg = _load_yaml(path)

    teacher_weights = _build_teacher_weights(cfg)
    teacher_configs = _build_teacher_configs(cfg)
    has_imagenet = "imagenet_teacher" in cfg
    has_med_general = (
        "medical_general_teacher" in cfg
        if mode == "online"
        else bool(cfg.get("offline", {})
                  .get("teacher_roles", {}).get("medical_general_name"))
    )
    streams, static_weights = infer_streams_from_teachers(
        teacher_configs, teacher_weights,
        has_imagenet=has_imagenet,
        has_medical_general=has_med_general,
    )
    assert len(streams) > 0, "empty stream registry"
    print(f"  streams ({len(streams)}): {streams}")

    loss_cfg = cfg.get("loss", {})
    bal_cfg = dict(loss_cfg.get("balancer", {})) or {}
    name = bal_cfg.pop("name", "uniform")
    assert name == expected_name, f"expected {expected_name!r} got {name!r}"
    print(f"  balancer name: {name}")

    if name == "uniform" and "weights" not in bal_cfg:
        bal_cfg["weights"] = static_weights

    bal = build_stream_balancer(name, streams, **bal_cfg)

    if name == "uniform":
        assert isinstance(bal, UniformStreamBalancer)
        # Each yaml-declared per-teacher weight must be reflected
        for k, v in static_weights.items():
            j = bal.name_to_idx[k]
            assert abs(bal.weights[j].item() - v) < 1e-4, (
                f"weight mismatch for {k}: yaml={v} balancer={bal.weights[j].item()}"
            )
        nonzero = sum(1 for s in static_weights.values() if abs(s - 1.0) > 1e-4)
        print(f"  uniform: {len(static_weights)} weights "
              f"({nonzero} non-default)")
    elif name == "uncertainty":
        assert isinstance(bal, UncertaintyStreamBalancer)
        assert bal.sigma.shape == (len(streams),)
        print(f"  uncertainty: σ shape = {tuple(bal.sigma.shape)}, "
              f"σ_init = {bal.sigma.detach().mean().item():.3f}")
    elif name == "adaloss":
        assert isinstance(bal, AdaLossStreamBalancer)
        assert bal.loss_ema.shape == (len(streams),)
        assert bal.warmup_steps >= 0
        print(f"  adaloss: ema shape = {tuple(bal.loss_ema.shape)}, "
              f"warmup_steps = {bal.warmup_steps}, "
              f"momentum = {bal.ema_momentum}")
    else:
        raise AssertionError(f"unhandled balancer name {name!r}")

    # Trainer also requires a non-empty modality list when enumerating
    # specific teachers
    n_specific = len(teacher_configs["medical_specific"])
    n_specific_streams = sum(1 for s in streams if s.startswith("medical_specific_"))
    assert n_specific == n_specific_streams, (
        f"specific teacher count {n_specific} != specific streams {n_specific_streams}"
    )

    # Sanity: dataset_names should mention every modality with a specific
    # teacher (else those streams will never be hit and the cost analysis is
    # misleading). Warn but don't fail.
    declared_mods = set(cfg.get("data", {}).get("dataset_names", []))
    teacher_mods = {tc["modality"] for tc in teacher_configs["medical_specific"]}
    missing = teacher_mods - declared_mods
    extra = declared_mods - teacher_mods - {"imagenet"}
    if missing:
        print(f"  [warn] modalities with a teacher but not in dataset_names: "
              f"{sorted(missing)}")
    if extra:
        print(f"  [warn] modalities in dataset_names but no teacher: "
              f"{sorted(extra)}")
    print("  ok.")


def main():
    failures: List[str] = []
    for rel, expected, mode in EXPERIMENT_YAMLS:
        try:
            _check_one_yaml(rel, expected, mode)
        except Exception as e:
            failures.append(f"{rel}: {e}")
            print(f"  FAIL: {e}")
    print("\n========================")
    if failures:
        print("FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print(f"All {len(EXPERIMENT_YAMLS)} yamls validated.")


if __name__ == "__main__":
    main()
