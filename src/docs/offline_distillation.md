# Offline Multi-Teacher Distillation for Med_RADIO

This document describes the offline-distillation pipeline added under
`src/preprocessing/feature_cache/`, `src/data/cached_*`, `src/trainer/offline_distillation_trainer.py`,
and `src/models/students/medencoder_s_offline.py`. It is the offline
counterpart of the original online pipeline (`src/trainer/distillation_trainer.py`,
`src/data/data.py:MultiDatasetManager`).

The motivation is twofold:

1. **Memory**: keep only the student on the accelerator. Teacher weights are
   never loaded at training time, freeing tens of GB and allowing much
   larger student batch sizes.
2. **Throughput**: teacher forwards run **once** per image and are reused
   across every epoch.

The offline pipeline also adds two losses absent from the online code:

- **Spatial similarity loss** (MedAlign-style) between student and a single
  *spatial teacher* (default `unimed_b`).
- **Orthogonality regulariser** on the student spatial adapter weights.

---

## 1. End-to-end usage

```bash
# 1) Cache teacher features (one-time, ~hours on 8x NPU; resumable).
bash scripts/run_extract_features_npu.sh

# 2) Train the student on cached features.
accelerate launch --multi_gpu --num_processes 8 \
    scripts/train_new_offline.py \
    --config configs/experiment/setting2_medical_only_offline.yaml
```

### Background extraction (`nohup`)

For long extraction runs, use the nohup wrapper. It detaches the job from
the current shell and writes a timestamped log under `logs/`:

```bash
bash scripts/run_extract_features_npu_nohup.sh
# -> Launched extraction in background.
#      PID = 123456
#      LOG = /path/to/Med_RADIO/logs/extract_20260503_153012.log
```

Override knobs the same way as the foreground launcher:

```bash
BATCH_SIZE=192 NUM_WORKERS=8 AUTOCAST_DTYPE=bfloat16 \
EXTRACT_CONFIG=configs/preprocessing/setting2_offline.yaml \
    bash scripts/run_extract_features_npu_nohup.sh
```

Tracking / management:

```bash
tail -f logs/extract_*.log                          # live log
ps -ef | grep extract_teacher_features | grep -v grep   # check ranks
npu-smi info                                        # NPU utilisation
pkill -f extract_teacher_features.py                # stop all 8 ranks
```

> The progress bars are written to stderr (tqdm default). When tailing the
> log, lines like `MRI/MRI_000.tar: 1.23kimg [00:42, 29.1it/s]` are normal.
> Append `2>/dev/null` to the nohup line if you only want per-tar `[ok n=...]`
> summaries.

`scripts/run_offline_distillation.sh` wraps both steps:

```bash
bash scripts/run_offline_distillation.sh extract   # cache only
bash scripts/run_offline_distillation.sh train     # train only (cache must exist)
bash scripts/run_offline_distillation.sh all       # both
```

---

## 2. Cache layout

Per source image tar `<data_root>/<glob>/X.tar` we write a sibling feature
tar:

```
<feat_root>/<modality>/X.feat.tar
```

The feature tar contains, for every sample key `K`:

| member                    | shape          | dtype  | required        |
|---------------------------|----------------|--------|-----------------|
| `K.cls.<teacher>.npy`     | `(D_t,)`       | bf16   | always          |
| `K.patch.<teacher>.npy`   | `(N_t, D_t)`   | bf16   | spatial teacher |
| `K.__key__.txt`           | utf-8 string   | —      | always          |
| `K.imghash.txt`           | sha1[:16] hex  | —      | always          |

Notes:

- **bf16 in numpy**: `numpy` cannot represent `bfloat16`, so we save the
  underlying `uint16` view together with the original shape via `np.savez`.
  See `src/preprocessing/feature_cache/cache_writer.py:tensor_to_bf16_bytes`.
- **Atomic writes**: shards are written to `X.feat.tar.tmp` and renamed on
  clean exit. Crashing mid-shard leaves no half-written final file.
- **Resume**: `extract_shard` calls `check_existing_shard` (mirrors
  Theia's WebDataset utility) and skips fully-written shards.
- **Alignment**: extraction iterates the source tar in stored order. The
  feature shard preserves that order, so the training-time reader can
  zip them sample-by-sample. Each sample additionally carries
  `__key__.txt` (asserted equal to the wds key) and `imghash.txt`.

---

## 3. Why we **don't** cache the spatial similarity matrix

For the spatial loss we follow MedAlign:

$$
\mathcal{L}_{spatial} = \mathrm{MSE}\bigl(P_s P_s^\top,\; P_t P_t^\top\bigr)
$$

with $P\in\mathbb R^{N\times D}$ the L2-normalised patch grid. Storing the
$N\times N$ matrix instead of the $N\times D$ patch tokens would cost more
disk space (e.g. $576^2\cdot 2\,\mathrm B \approx 660\,\mathrm{KB}$) than
the patches ($576\cdot 1024\cdot 2\,\mathrm B \approx 1.18\,\mathrm{MB}$
for D=1024 — actually close, but patches are also useful for additional
losses). We therefore cache `patch_tokens` and recompute the
similarity matrix on-the-fly inside `spatial_similarity_loss`.

---

## 4. Why orthogonality is a **student-only** loss

The orthogonality term

$$
\mathcal{L}_{ortho}(W) = \frac{1}{D^2} \bigl\| W W^\top - I \bigr\|_F^2
$$

acts on the student spatial adapter weight $W$ inside
`MedencoderOffline.spatial_adapter`. There is nothing to cache.

---

## 5. NPU-fastest extraction recipe (8x 64 GB Ascend)

`scripts/run_extract_features_npu.sh` ships defaults tuned for one node of
8x 64 GB Ascend NPUs. The critical settings:

| knob                | default      | rationale                                     |
|---------------------|--------------|-----------------------------------------------|
| `NUM_PROCESSES`     | 8            | one process per NPU                           |
| `BATCH_SIZE`        | 128          | fits ViT-B teachers at 224x224 in <10 GB      |
| `NUM_WORKERS`       | 8            | per-process workers for decode+transform      |
| `AUTOCAST_DTYPE`    | `bfloat16`   | matches the on-disk dtype; no extra accuracy loss |
| `OMP_NUM_THREADS`   | 2            | avoid OMP oversubscription                    |

### What makes it fast?

1. **Process-level shard sharding.** `accelerate` slices the tar list by
   `process_index :: num_processes`. Each process writes its own feature
   tars; there is no cross-process synchronisation, so 8 NPUs run at full
   utilisation.
2. **Worker-level decode+transform.** `extract_shard` builds an
   `IterableDataset` over the source tar that decodes JPEGs and applies all
   teacher-specific transforms in DataLoader workers. The NPU only sees
   ready-to-forward batches. Without this, decode dominates and the NPU
   sits idle ~70% of the time.
3. **bfloat16 autocast.** All teachers run under `torch.autocast` with
   `bfloat16`. We already serialise outputs as bf16, so this introduces no
   extra precision loss versus a hypothetical fp32 forward.
4. **Resume-safe.** Re-running the script after a crash skips fully-written
   shards via `check_existing_shard`, so you can `Ctrl+C` and restart with
   no rework.

### Tuning checklist

- **OOM** → halve `BATCH_SIZE`. ViT-B fits comfortably; if you add a heavy
  ViT-L teacher (e.g. dinov3) drop to 64.
- **NPU utilisation low** → raise `NUM_WORKERS` (CPU-bound decode is the
  usual bottleneck for many small jpegs).
- **Disk bandwidth saturated** → distribute the cache root across NVMe
  drives by symlinking `<feat_root>/<modality>` to per-disk paths.
- **Adding a teacher** → if it isn't in the open_clip whitelist of
  `TeacherFeatureAdapter`, add a branch returning `(cls, patch)`.

### Storage estimate

For the setting-2 medical pool (~2M images):

| component         | per-sample size (bf16)     | total at 2M    |
|-------------------|----------------------------|----------------|
| `unimed_b` cls    | 512 dim × 2 B = 1 KB       | ~2 GB          |
| `unimed_b` patch  | 196 × 512 × 2 B ≈ 200 KB   | ~400 GB        |
| 1 specific cls    | 512–1024 × 2 B ≈ 1–2 KB    | ~2–4 GB        |
| key + hash text   | ~64 B                      | ~0.1 GB        |

If 400 GB is too large, drop `extract_patch: true` for `unimed_b` (then
spatial loss is disabled at training time, which matches setting-1).

---

## 6. Training-side data flow

```
<image_tar>  ─┐                                    ┌─► student.forward(x)
              │  iter_paired_shard                  │       │
<feat_tar>   ─┴─► (key, image, teacher_feats)  ────┤       │
                                                   │       ▼
                                       collate_paired   {cls, patch_tokens,
                                                         patch_tokens_adapted,
                                                         general_projections,
                                                         medical_projections}
                                                   │       │
                                                   ▼       ▼
                                  CachedMultiDatasetManager.combined_iterator
                                                   │
                                                   ▼
                              OfflineDistillationTrainer.train_epoch_combined_cached
                                       │
                                       ├── per-modality cls loss (vs cached cls)
                                       ├── spatial loss (vs cached spatial-teacher patches)
                                       └── orthogonality loss (W W^T - I)
```

### Alignment guarantees

- **Shard pairing** is deterministic: `<X>.tar` ↔ `<feat_root>/<mod>/<X>.feat.tar`.
- **Order** inside each pair is asserted: `iter_paired_shard` reads both tars
  with the same iterator and asserts `image_key == feat_key` for every
  sample.
- **Belt-and-braces**: the feature side carries `__key__.txt`; we compare
  it with the wds key and raise on mismatch.

---

## 7. Loss configuration

Top-level `loss:` block in
`configs/experiment/setting2_medical_only_offline.yaml`:

```yaml
loss:
  type: angle                  # cls loss (cosine | mse | l1 | smooth_l1 | angle)
  spatial_weight: 1.0          # weight of MedAlign similarity-matrix MSE
  spatial_target_side: 24      # 24x24 = 576 tokens; resampled bilinearly
  spatial_teacher_name: unimed_b
  orthogonality_weight: 0.01   # weight of ||W W^T - I||_F^2 / D^2
```

Cls loss reuses `angular_distance` from `src/trainer/distillation_trainer.py`.

---

## 8. File map

| role                            | file                                                                             |
|---------------------------------|----------------------------------------------------------------------------------|
| Tar shard writer (bf16, atomic) | `src/preprocessing/feature_cache/cache_writer.py`                                |
| Teacher cls/patch adapter       | `src/preprocessing/feature_cache/teacher_adapters.py`                            |
| Per-shard extraction loop       | `src/preprocessing/feature_cache/extract.py`                                     |
| Cache integrity scanner         | `src/preprocessing/feature_cache/integrity.py`                                   |
| Extraction CLI                  | `scripts/extract_teacher_features.py`                                            |
| NPU launch wrapper              | `scripts/run_extract_features_npu.sh`                                            |
| NPU launch wrapper (nohup)      | `scripts/run_extract_features_npu_nohup.sh`                                      |
| End-to-end wrapper              | `scripts/run_offline_distillation.sh`                                            |
| Extraction config               | `configs/preprocessing/setting2_offline.yaml`                                    |
| Image+feature tar reader        | `src/data/cached_teacher_dataset.py`                                             |
| Cached multi-modality manager   | `src/data/cached_dataset_manager.py`                                             |
| Student w/ spatial readout      | `src/models/students/medencoder_s_offline.py`                                    |
| Offline trainer                 | `src/trainer/offline_distillation_trainer.py`                                    |
| Training launcher               | `scripts/train_new_offline.py`                                                   |
| Training config                 | `configs/experiment/setting2_medical_only_offline.yaml`                          |

---

## 9. Caveats

- **Augmentation**: the cache stores teacher outputs of a single fixed
  pre-processing per teacher (the teacher's own `get_model_transform`).
  The student side may use independent augmentations. If you need
  multi-view distillation, you'd cache multiple views per sample.
- **Teacher-set is fixed**: changing the teacher list (or adding patch
  output for a teacher) requires re-extracting. Use `--teachers` /
  `--modalities` to extend incrementally.
- **`imghash.txt` is best-effort** at training time: the cached hash is
  over raw JPEG bytes, while the loader sees a re-decoded PIL image.
  Use `src/preprocessing/feature_cache/integrity.py` for offline
  byte-exact verification across the whole cache.
- **Spatial teacher choice**: the spatial loss only fires for samples
  whose `teacher_feats` contains the configured `spatial_teacher_name`
  *and* a `patch` member. If you cached patches for only some modalities,
  the loss naturally skips the rest.
