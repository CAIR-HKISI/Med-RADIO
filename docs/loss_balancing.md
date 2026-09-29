# Multi-Teacher Loss Balancing

Stream balancers combine a dict of per-teacher scalar losses into one total
loss. Used by online distillation (`scripts/train.py`) and the optional
offline path (`scripts/train_offline.py`).

Source: [`src/balancing/`](../src/balancing/) and trainer hooks in
[`distillation_trainer.py`](../src/trainer/distillation_trainer.py) /
[`offline_distillation_trainer.py`](../src/trainer/offline_distillation_trainer.py).

## Streams

Each input batch is paired with **one** active teacher per modality stream:

| Stream | Teacher |
|--------|---------|
| `multi_modal` | UniMed-CLIP (generalist) |
| `US` | URFM |
| `MRI` | Curia |
| `CT` | Curia |
| `Histo` | GPFM |
| `Derm` | PanDerm |

The trainer returns a scalar angular loss per stream; the balancer combines
them. AMTML is not used (it would require every teacher to score every input).

## Balancers

| Name | Role |
|------|------|
| `uniform` | Static yaml weights. Default recipe uses `weight ≈ 1/Disp`; the uniform baseline uses all weights `1.0`. |
| `uncertainty` | Kendall '18 learnable σ per stream. |
| `adaloss` | EMA inverse-loss weights per stream. |

## Config map

| Yaml | Script | Role |
|------|--------|------|
| `configs/experiment/distill_online.yaml` | `scripts/train.py` | Default (dispersion inverse) |
| `configs/experiment/balance_uniform.yaml` | `scripts/train.py` | Uniform balancing |
| `configs/experiment/balance_uncertainty.yaml` | `scripts/train.py` | Uncertainty balancing |
| `configs/experiment/balance_adaloss.yaml` | `scripts/train.py` | AdaLoss balancing |
| `configs/experiment/distill_no_generalist.yaml` / `distill_vit_base.yaml` | `scripts/train.py` | Recipe variants |
| `configs/experiment/distill_offline.yaml` | `scripts/train_offline.py` | Offline feature-cache |

## Quick commands

```bash
accelerate launch --multi_gpu --num_processes 6 scripts/train.py \
  --config configs/experiment/distill_online.yaml

accelerate launch --multi_gpu --num_processes 6 scripts/train.py \
  --config configs/experiment/balance_uncertainty.yaml
```
