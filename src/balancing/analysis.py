"""Offline analysis helpers for balancing experiments.

Each training run writes one JSON record per logging step to
``<exp_dir>/logs/metrics.jsonl``.  This module turns those files into
pandas DataFrames so you can compare experiments side-by-side without a
swanlab/wandb account.

Canonical metric keys produced by the trainers (see
:meth:`BaseTrainer.log_metrics`):

* ``loss/total``
* ``stream/<stream_name>/raw``
* ``stream/<stream_name>/weight``
* ``stream/<stream_name>/weighted``
* ``balancer/sigma/<stream_name>``      (uncertainty balancer only)
* ``balancer/ema/<stream_name>``        (adaloss balancer only)
* ``aux/spatial/<modality>``, ``aux/ortho`` (offline trainer only)
* ``lr``

Typical usage::

    from src.balancing.analysis import load_run, compare_runs

    df = load_run('experiments/setting2_balance_exp2_uncertainty_2025xxxx_xxxxxx')
    print(df.filter(regex='^stream/.+/weight$').tail())

    cmp = compare_runs([
        'experiments/setting2_balance_exp1_uniform_*',
        'experiments/setting2_balance_exp2_uncertainty_*',
        'experiments/setting2_balance_exp3_adaloss_*',
    ])
    cmp.pivot(index='step', columns='run', values='loss/total').plot()
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import pandas as pd

PathLike = Union[str, Path]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _resolve_jsonl(exp_dir: PathLike) -> Path:
    """Return the ``metrics.jsonl`` for ``exp_dir``, with a glob fallback."""
    p = Path(exp_dir)
    candidates: List[Path] = []
    if p.is_file() and p.suffix == ".jsonl":
        return p
    if (p / "logs" / "metrics.jsonl").is_file():
        return p / "logs" / "metrics.jsonl"
    # Allow callers to pass a glob like ``experiments/foo_*``.
    for hit in sorted(glob.glob(str(p))):
        candidate = Path(hit) / "logs" / "metrics.jsonl"
        if candidate.is_file():
            candidates.append(candidate)
    if not candidates:
        raise FileNotFoundError(f"No metrics.jsonl under {exp_dir!r}")
    if len(candidates) > 1:
        # Pick the most recent run.
        candidates.sort(key=lambda c: c.stat().st_mtime)
    return candidates[-1]


def load_run(exp_dir: PathLike) -> pd.DataFrame:
    """Load a single run's ``metrics.jsonl`` into a DataFrame.

    The returned frame has one row per ``log_metrics`` call and columns
    for every metric ever emitted (rows where a metric was not present
    contain ``NaN``).
    """
    path = _resolve_jsonl(exp_dir)
    rows: List[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # Skip half-flushed lines from interrupted runs.
                continue
    df = pd.DataFrame(rows)
    if "step" in df.columns:
        df = df.sort_values("step").reset_index(drop=True)
    df.attrs["source"] = str(path)
    df.attrs["run"] = path.parent.parent.name  # exp_dir name
    return df


def load_runs(
    exp_dirs: Iterable[PathLike],
    names: Optional[Sequence[str]] = None,
) -> List[pd.DataFrame]:
    """Load several runs; entries that do not resolve are skipped with a warning."""
    dirs = list(exp_dirs)
    out: List[pd.DataFrame] = []
    for i, d in enumerate(dirs):
        try:
            df = load_run(d)
        except FileNotFoundError as e:
            print(f"[analysis] skipping {d}: {e}")
            continue
        if names is not None and i < len(names):
            df.attrs["run"] = names[i]
        out.append(df)
    return out


# --------------------------------------------------------------------------- #
# Reshaping helpers
# --------------------------------------------------------------------------- #
def stream_long(df: pd.DataFrame, kind: str = "weight") -> pd.DataFrame:
    """Melt ``stream/<name>/<kind>`` columns into long form.

    Args:
        df: frame from :func:`load_run`.
        kind: one of ``raw`` / ``weight`` / ``weighted``.

    Returns a frame with columns ``step, stream, value``.
    """
    suffix = f"/{kind}"
    cols = [c for c in df.columns if c.startswith("stream/") and c.endswith(suffix)]
    if not cols:
        return pd.DataFrame(columns=["step", "stream", "value"])
    long = df.melt(
        id_vars=["step"], value_vars=cols, var_name="stream", value_name="value",
    )
    long["stream"] = (
        long["stream"]
        .str.removeprefix("stream/")
        .str.removesuffix(suffix)
    )
    return long.dropna(subset=["value"]).reset_index(drop=True)


def compare_runs(
    exp_dirs: Iterable[PathLike],
    metric: str = "loss/total",
    names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Build a long DataFrame of ``[step, run, value]`` for one metric across runs."""
    frames = load_runs(exp_dirs, names=names)
    out: List[pd.DataFrame] = []
    for df in frames:
        if metric not in df.columns:
            print(f"[analysis] {df.attrs['run']!r} missing metric {metric!r}; skipping")
            continue
        sub = df[["step", metric]].dropna().rename(columns={metric: "value"})
        sub["run"] = df.attrs["run"]
        out.append(sub)
    if not out:
        return pd.DataFrame(columns=["step", "run", "value"])
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- #
# Plotting (matplotlib only — keep dependencies light)
# --------------------------------------------------------------------------- #
def plot_stream_weights(df: pd.DataFrame, ax=None, title: Optional[str] = None):
    """Plot per-stream weight trajectories from a single run."""
    import matplotlib.pyplot as plt

    long = stream_long(df, kind="weight")
    if long.empty:
        raise ValueError("No stream/*/weight columns found in this run.")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    for name, g in long.groupby("stream"):
        ax.plot(g["step"], g["value"], label=name, alpha=0.85)
    ax.set_xlabel("step")
    ax.set_ylabel("weight")
    ax.set_title(title or f"Stream weights — {df.attrs.get('run', '')}")
    ax.legend(loc="best", fontsize=8, ncol=2)
    return ax


def plot_loss_curves(df: pd.DataFrame, ax=None, title: Optional[str] = None):
    """Plot total + per-stream weighted losses from a single run."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    if "loss/total" in df.columns:
        ax.plot(df["step"], df["loss/total"], label="total", lw=2, color="black")
    long = stream_long(df, kind="weighted")
    for name, g in long.groupby("stream"):
        ax.plot(g["step"], g["value"], label=name, alpha=0.6)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(title or f"Losses — {df.attrs.get('run', '')}")
    ax.legend(loc="best", fontsize=8, ncol=2)
    return ax


__all__ = [
    "load_run",
    "load_runs",
    "stream_long",
    "compare_runs",
    "plot_stream_weights",
    "plot_loss_curves",
]
