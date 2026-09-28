# Med_RADIO

**Med_RADIO** upgrades a medical vision **generalist** by distilling complementary knowledge from modality **specialists** into a single student encoder. Teachers stay frozen; only the student and lightweight projectors are trained. At inference, teachers and projectors are discarded.

This repository provides the training and evaluation code for **online** and **offline** multi-teacher distillation, plus linear-probing evaluation and teacher-feature statistics tools.

## Features

- Multi-teacher distillation with teacher-specific projectors
- **Online** distillation (teachers loaded at train time)
- **Offline** distillation (cached teacher features; lower memory)
- Modality-aligned data streams and loss / stream balancing
- Linear probing (`lincls`) evaluation
- Teacher feature statistics utilities (`teacher_stats/`)

## Code layout

```text
src/
  balancing/        # stream / loss balancers
  data/             # online & offline datasets
  models/           # student encoders + teacher wrappers
  preprocessing/    # offline teacher feature cache
  trainer/          # online & offline trainers, lincls
  utils/
scripts/            # train / extract / lincls entrypoints
configs/            # experiment, teacher, student, lincls YAMLs
teacher_stats/      # teacher feature analysis scripts
```

Teacher **wrappers** live under `src/models/teachers/*.py`. Upstream teacher codebases and checkpoints are **not** bundled; install or download them separately and point configs / defaults to your local paths.

## Install

```bash
git clone <this-repo-url> Med_RADIO
cd Med_RADIO
pip install -r requirements.txt
```

Edit YAML configs under `configs/` and replace `/path/to/...` placeholders with your data, cache, and weight roots.

## Quickstart

### Online distillation

```bash
accelerate launch --multi_gpu --num_processes 8 \
  scripts/train_new.py \
  --config configs/experiment/setting2_medical_only.yaml
```

### Offline distillation

```bash
# 1) Cache teacher features (one-time)
python scripts/extract_teacher_features.py \
  --config configs/preprocessing/setting2_offline.yaml

# 2) Train student on cached features
accelerate launch --multi_gpu --num_processes 8 \
  scripts/train_new_offline.py \
  --config configs/experiment/setting2_medical_only_offline.yaml
```

NPU / Ascend launchers under `scripts/` are optional examples; the Python entrypoints are the primary interface.

### Linear probing

```bash
python scripts/train_lincls_cached.py \
  --config configs/lincls/lincls_example.yaml
```

More detail: [`src/docs/offline_distillation.md`](src/docs/offline_distillation.md), [`src/docs/loss_balancing.md`](src/docs/loss_balancing.md).

## Data and weights

This release is **code-only**:

- Medical images / WebDataset shards are not redistributed. Prepare your own corpus (e.g. UniMed-CLIP-style WDS) and set paths in configs.
- Teacher and student checkpoints are not included. Download upstream teacher weights yourself; publish or download student weights separately if available.

## Citation

If you use this code, please cite the Med_RADIO paper (bibtex to be updated upon publication).

```bibtex
@inproceedings{medradio,
  title={Med_RADIO},
  author={},
  year={2026}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).

Third-party teacher models retain their own licenses; obtain and use them according to upstream terms.
