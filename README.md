# Med-RADIO

Official code for **Med-RADIO**, from the
[Centre for Artificial Intelligence and Robotics (CAIR)](https://www.cair-cas.org.hk/),
Hong Kong Institute of Science & Innovation, Chinese Academy of Sciences (CAS).

**Med-RADIO** compresses complementary knowledge from a medical generalist and modality specialists into one student vision encoder via multi-teacher distillation. Teachers stay frozen; only the student and lightweight translator heads are trained. At inference, teachers and translators are discarded.

This repository provides online multi-teacher distillation, optional offline feature-cache training, linear probing / fine-tuning, and teacher angular-dispersion estimation.

**Repository:** [github.com/CAIR-HKISI/Med-RADIO](https://github.com/CAIR-HKISI/Med-RADIO)

## Features

- Modality-aligned multi-teacher distillation
- Dispersion-balanced angular loss, plus uniform / uncertainty / AdaLoss balancing
- Optional offline feature-cache distillation (lower GPU memory)
- Linear probing and full fine-tuning evaluation
- Teacher feature statistics (`teacher_stats/`)

## Layout

```text
src/            # distillation core (models, data, trainer, balancing)
scripts/        # train / extract / lincls entrypoints
configs/        # experiment, teacher, student YAMLs
docs/           # method notes
tools/          # optional shard prep + balancing analysis
teacher_stats/  # Disp(Θ) estimation
```

Default teachers: UniMed, Curia, URFM, PanDerm, GPFM. Upstream teacher codebases and checkpoints are **not** bundled.

Training defaults to **CUDA GPUs** via Hugging Face Accelerate. Metrics log to local `metrics.jsonl` and optionally [SwanLab](https://swanlab.cn/).

## Install

```bash
git clone https://github.com/CAIR-HKISI/Med-RADIO.git
cd Med-RADIO
pip install -e .
# or: pip install -r requirements.txt
```

Edit YAML configs under `configs/` and replace `/path/to/...` placeholders. UniMed teachers need the UniMed OpenCLIP build available as `src.models.teachers.open_clip_unimed` (or on `PYTHONPATH`); it is not vendored here.

## Quickstart (online)

```bash
accelerate launch --multi_gpu --num_processes 6 \
  scripts/train.py \
  --config configs/experiment/distill_online.yaml \
  --mixed-precision fp16
```

| Config | Role |
|--------|------|
| `configs/experiment/distill_online.yaml` | Default multi-teacher recipe |
| `configs/experiment/balance_uniform.yaml` | Uniform balancing |
| `configs/experiment/balance_uncertainty.yaml` | Uncertainty balancing |
| `configs/experiment/balance_adaloss.yaml` | AdaLoss balancing |
| `configs/experiment/distill_no_generalist.yaml` | Without generalist teacher |
| `configs/experiment/distill_vit_base.yaml` | ViT-Base student |

Estimate angular dispersions with `teacher_stats/` before changing the static `weight` fields in `distill_online.yaml`.

### Linear probing / fine-tuning

```bash
python scripts/train_lincls.py --config configs/lincls/linear_probe.yaml
python scripts/train_lincls.py --config configs/lincls/finetune.yaml
```

## Customize for your project

1. **Teachers** — add or edit a YAML under `configs/teacher/` (`target`, checkpoint path, `output_cls_dim`).
2. **Streams** — in an experiment YAML under `configs/experiment/`, list `medical_specific_teachers` (one entry per modality) and set matching `data.dataset_names`.
3. **Weights** — set each stream `weight` (start from `1.0`, or ≈ `1/Disp` via `teacher_stats/`); pick `loss.balancer.name` as `uniform` / `uncertainty` / `adaloss`.
4. **Data** — set `data.roots` (or `data.train_dir`) in the experiment YAML, or edit defaults in `src/data/wds_streams.py`.
5. **Train** — `accelerate launch scripts/train.py --config configs/experiment/<your_recipe>.yaml`.
6. **Inference** — load the checkpoint and use only `student.encoder` (drop teachers and translators).

## Optional: offline distillation

Lower-memory path that caches teacher features once, then trains the student without loading teachers. Details: [`docs/offline_distillation.md`](docs/offline_distillation.md).

```bash
accelerate launch scripts/extract_teacher_features.py \
  --config configs/preprocessing/extract_features.yaml

accelerate launch --multi_gpu --num_processes 6 \
  scripts/train_offline.py \
  --config configs/experiment/distill_offline.yaml
```

Balancing notes: [`docs/loss_balancing.md`](docs/loss_balancing.md). Optional helpers: `tools/`, `teacher_stats/`.

## Data and weights

This release is **code-only**:

- Medical images / WebDataset shards are not redistributed. Prepare your own modality-aligned corpus (six streams: `multi_modal`, `CT`, `MRI`, `US`, `Derm`, `Histo`) and set paths via `data.roots` / `data.train_dir`.
- Teacher and student checkpoints are not included. Download upstream teacher weights yourself; publish or download student weights separately if available.

## License

Apache License 2.0. See [LICENSE](LICENSE).

Third-party teacher models retain their own licenses; obtain and use them according to upstream terms.

---

**Centre for Artificial Intelligence and Robotics (CAIR), Hong Kong Institute of Science & Innovation, Chinese Academy of Sciences (CAS)**

[Website](https://www.cair-cas.org.hk/) · [GitHub](https://github.com/CAIR-HKISI) · [Hugging Face](https://huggingface.co/CAIR-HKISI)
