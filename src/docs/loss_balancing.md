# Multi-Teacher Loss Balancing

This module unifies the four "Tab. 5 balancing" rebuttal experiments under a
single abstraction: a **stream balancer** that combines a dict of
per-teacher scalar losses into one total loss.

> Source: [src/balancing/](../balancing/) and trainer hooks in
> [src/trainer/distillation_trainer.py](../trainer/distillation_trainer.py)
> + [src/trainer/offline_distillation_trainer.py](../trainer/offline_distillation_trainer.py).

---

## 1. What is a "stream"?

In the modality-stream distillation setup each input image is paired with
**one** teacher per stream:

| Stream key                     | Teacher source                                  |
|--------------------------------|-------------------------------------------------|
| `imagenet`                     | Layer-1 ImageNet teacher (optional)             |
| `medical_general_<modality>`   | Layer-2 medical-general teacher (optional)      |
| `medical_specific_<modality>`  | Layer-3 modality-specific teacher (one per modality) |

The trainer's `compute_distillation_loss(student, [teacher])` returns a
single scalar per stream (cosine `1 - cos`, or angular `θ²`). The balancer
combines these scalars; it does **not** know about feature dimensions.

This is why AMTML is **not** included as a Tab.5 row: AMTML requires every
teacher to score every input, but in the modality-stream setup only one
teacher is ever active per image.

---

## 2. The four registered balancers

All live in [src/balancing/stream_balancer.py](../balancing/stream_balancer.py).

### 2.1 `UniformStreamBalancer` — `name: uniform`

```text
total = sum_k (w_k * l_k)
```

`w_k` are static yaml floats. Used by:

- **EXP-1** (all weights = 1.0)
- **EXP-5** online & offline (handcrafted divergence-inverse weights)

Default behaviour when `loss.balancer` is omitted: build a uniform balancer
populated from the legacy `imagenet_weight` / `medical_general_weights` /
`medical_specific_weights` entries, so old yamls still run.

### 2.2 `UncertaintyStreamBalancer` — `name: uncertainty`

Kendall '18 (CVPR 2018), stable variant:

```math
loss = sum_k [ 0.5 / σ_k² · l_k + log(1 + σ_k²) ]
```

- One learnable `σ_k` per stream.
- Sigmas are placed in a **no-decay** optimizer group automatically (weight
  decay would shrink σ → 0 and explode the weight 0.5/σ²).
- A stream that is missing from a step contributes nothing; its σ receives
  no gradient that step.

Used by **EXP-2**.

### 2.3 `AdaLossStreamBalancer` — `name: adaloss`

```math
w_k = λ / EMA(l_k);    optionally rescaled so Σ w_k = #active streams
```

- Per-stream EMA buffer (no learnable parameters).
- During the first `warmup_steps` global steps, all weights are forced to
  `1.0` while the EMA is being primed.
- For DDP correctness the trainer feeds the EMA cross-rank-averaged
  scalars (`accelerator.reduce(..., 'mean')`) so all ranks share the same
  buffer state.
- First time a stream is seen, the EMA jumps directly to that observation
  (instead of blending with `ema_init`); removes warmup sensitivity.

Used by **EXP-3**.

### 2.4 (Cancelled) AMTML
See `src/balancing/amtml_balancer.py` for the K-feature variant. It is
exposed via `build_balancer(...)` for ablations on a different setup but is
**not** wired into either trainer.

---

## 3. How to use

### 3.1 Yaml schema

```yaml
loss:
  type: balanced              # keeps existing single-loss path (cosine | angle)
  balancer:
    name: uniform | uncertainty | adaloss
    # uniform-only:
    weights: { imagenet: 0.5, medical_specific_CT: 2.0, ... }   # optional;
                                                                # auto-filled
                                                                # from per-teacher
                                                                # `weight:` if absent
    # uncertainty-only:
    sigma_init: 1.0
    # adaloss-only:
    ada_lambda: 1.0
    ema_momentum: 0.99
    ema_init: 1.0
    warmup_steps: 300
    normalize: true
```

### 3.2 Trainer wiring

```python
from src.balancing import build_stream_balancer, infer_streams_from_teachers

stream_names, static_weights = infer_streams_from_teachers(
    teacher_configs, teacher_weights,
    has_imagenet=imagenet_teacher is not None,
    has_medical_general=medical_general_teacher is not None,
)
balancer = build_stream_balancer('uncertainty', stream_names, sigma_init=1.0)

# put balancer params (uncertainty σ) in a no-decay group
optimizer = torch.optim.AdamW(
    [{'params': model.parameters(), 'weight_decay': wd}] + balancer.param_groups(wd),
    lr=lr,
)

model, balancer, optimizer, scheduler = accelerator.prepare(
    model, balancer, optimizer, scheduler
)

# inside the train loop
stream_losses: Dict[str, Tensor] = {}
for modality in batches:
    stream_losses[f'medical_specific_{modality}'] = compute_loss(...)
total_loss, used_w = balancer(stream_losses)
accelerator.backward(total_loss)
```

The trainer logs `{stream}/raw`, `{stream}/weight`, `{stream}/weighted` for
each active stream.

---

## 4. Mapping to rebuttal experiments

| Yaml (configs/experiment) | Run via | Tab.5 row |
|---|---|---|
| `setting2_balance_exp1_uniform.yaml`     | `scripts/train_v1.py`         | EXP-1 Uniform |
| `setting2_balance_exp2_uncertainty.yaml` | `scripts/train_v1.py`         | EXP-2 Uncertainty |
| `setting2_balance_exp3_adaloss.yaml`     | `scripts/train_v1.py`         | EXP-3 AdaLoss |
| `setting2_medical_only_uinmed_3.yaml`    | `scripts/train_v1.py`         | EXP-5 Online (divergence inverse) |
| `setting2_balance_exp5_offline.yaml`     | `scripts/train_new_offline.py` | EXP-5 Offline (Tab.7 cost) |

Pre-extraction for the offline run:

```bash
accelerate launch scripts/extract_teacher_features.py \
  --config configs/preprocessing/setting2_uinmed_3_offline.yaml
```

---

## 5. Tests

[src/balancing/test_balancers.py](../balancing/test_balancers.py) — original
K-feature balancer tests (AMTML / AdaLoss / Uncertainty CLS variants).

[src/balancing/test_stream_balancers.py](../balancing/test_stream_balancers.py)
— stream-level unit tests (uniform weight application, uncertainty σ
gradient routing, AdaLoss warmup + EMA invariance, factory, stream
inference).

[src/balancing/test_integration.py](../balancing/test_integration.py) —
end-to-end smoke test that builds a tiny student / fake teacher tensors and
runs a few optimizer steps under each of the three balancers, asserting
loss decreases and used weights are reported correctly.

Run all three before launching real experiments:

```bash
cd /path/to/Med_RADIO
python src/balancing/test_balancers.py
python src/balancing/test_stream_balancers.py
python src/balancing/test_integration.py
```
bash scripts/run_balancing_tests.sh

---

## 6. Logging & offline analysis

Every step (every 16 micro-batches by default) the trainers emit a flat
metrics dict to **two independent sinks** via `BaseTrainer.log_metrics`:

| Sink     | Enabled by                                                     | Where                              |
|----------|----------------------------------------------------------------|------------------------------------|
| swanlab  | default on; `logging.swanlab_enabled: false` or `SWANLAB_DISABLE=1` to disable | swanlab cloud (`Med-RADIO` / `CHU`) |
| JSONL    | always on                                                      | `<exp_dir>/logs/metrics.jsonl`     |

A failure in either sink is caught and never crashes training. The
swanlab `experiment_name` is taken directly from the yaml's
`experiment_name` so each balancing variant lands as its own run in the
shared dashboard.

### Canonical metric keys

The trainers emit a fixed naming scheme so swanlab groups panels
automatically and `pandas` can filter with simple regexes:

```
loss/total                         # sum of all weighted streams + aux
stream/<stream>/raw                # raw per-stream scalar (cosine 1-cos / θ²)
stream/<stream>/weight             # applied weight (static / σ-derived / ada)
stream/<stream>/weighted           # weight × raw

balancer/sigma/<stream>            # uncertainty learnable σ
balancer/ema/<stream>              # adaloss EMA of L_k

aux/spatial/<modality>             # offline trainer spatial similarity
aux/ortho                          # offline trainer orthogonality

lr                                 # current learning rate
```

`<stream>` is one of `imagenet`, `medical_general_<modality>`,
`medical_specific_<modality>` (modality ∈ `{CT, MRI, US, Derm, Histo, Xray}`
in setting-2). Streams missing from a batch contribute no row for that
step (swanlab handles the gap; pandas treats them as `NaN`).

### Comparing experiments in Python

[src/balancing/analysis.py](../balancing/analysis.py) provides pandas
helpers built on top of the JSONL sink so you can replay all four
exp-1/2/3/5 runs without any cloud dashboard:

```python
from src.balancing.analysis import (
    load_run, compare_runs, plot_stream_weights, plot_loss_curves,
)

# 1) Single-run inspection — uncertainty σ + derived weights
df = load_run('experiments/setting2_balance_exp2_uncertainty_*')
plot_stream_weights(df)
df.filter(regex=r'^balancer/sigma/').tail()

# 2) Cross-run comparison — total loss across the four balancers
cmp = compare_runs(
    [
        'experiments/setting2_balance_exp1_uniform_*',
        'experiments/setting2_balance_exp2_uncertainty_*',
        'experiments/setting2_balance_exp3_adaloss_*',
        'experiments/setting2_balance_exp5_offline_*',
    ],
    metric='loss/total',
    names=['uniform', 'uncertainty', 'adaloss', 'offline-uniform'],
)
cmp.pivot(index='step', columns='run', values='value').plot(figsize=(10, 4))
```

Globs are auto-resolved to the most recent matching
`experiments/*/logs/metrics.jsonl`.



# EXP-1 uniform online
accelerate launch --multi_gpu --num_processes 8 scripts/train_v1.py \
  --config configs/experiment/setting2_balance_exp1_uniform.yaml

# EXP-2 uncertainty online
accelerate launch --multi_gpu --num_processes 8 scripts/train_v1.py \
  --config configs/experiment/setting2_balance_exp2_uncertainty.yaml

# EXP-3 adaloss online
accelerate launch --multi_gpu --num_processes 8 scripts/train_v1.py \
  --config configs/experiment/setting2_balance_exp3_adaloss.yaml

# EXP-5 online (legacy yaml, divergence-inverse weights)
accelerate launch --multi_gpu --num_processes 8 scripts/train_v1.py \
  --config configs/experiment/setting2_medical_only_uinmed_3.yaml

# EXP-5 offline: extract once, then train
accelerate launch scripts/extract_teacher_features.py \
  --config configs/preprocessing/setting2_uinmed_3_offline.yaml
accelerate launch --multi_gpu --num_processes 8 scripts/train_new_offline.py \
  --config configs/experiment/setting2_balance_exp5_offline.yaml