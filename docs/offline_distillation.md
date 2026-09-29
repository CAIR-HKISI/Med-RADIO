# Offline Multi-Teacher Distillation (optional)

Lower-memory alternative to online distillation. Teacher forwards run once into
a feature cache; training then loads only the student.

Code: `src/preprocessing/feature_cache/`, `src/data/cached_*`,
`src/trainer/offline_distillation_trainer.py`,
`src/models/students/distill_student_offline.py`.

## Usage

```bash
# 1) Cache teacher features (one-time)
accelerate launch scripts/extract_teacher_features.py \
  --config configs/preprocessing/extract_features.yaml

# 2) Train student on the cache
accelerate launch --multi_gpu --num_processes 6 \
  scripts/train_offline.py \
  --config configs/experiment/distill_offline.yaml
```

Point `offline.feat_root` / `output_root` at your cache directory. Teacher
assignment matches `configs/experiment/distill_online.yaml`.

## Notes

- Spatial similarity loss and an orthogonality regulariser are available in
  the offline trainer (see `loss.spatial_*` / `orthogonality_weight` in
  `distill_offline.yaml`).
- This path is a **code convenience** for lower GPU memory; the default
  recipe is online distillation.
