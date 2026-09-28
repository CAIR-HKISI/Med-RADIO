"""CLI: extract teacher features into WebDataset feature shards.

Example
-------
    accelerate launch scripts/extract_teacher_features.py \
        --config configs/preprocessing/setting2_offline.yaml \
        --modalities CT,MRI,US,Derm,Histo

The script:
1. Loads each teacher (frozen, eval, on the local accelerator device).
2. Iterates the source image tars listed in `src/data/data.py::train_dir`.
3. Per-tar, calls `feature_cache.extract.extract_shard` to write
   `<output_root>/<modality>/<stem>.feat.tar` aligned with the source tar.
4. Tar list is sliced across processes by `accelerate` (one process owns one
   contiguous slice; no shared writer state).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator, InitProcessGroupKwargs
from tqdm.auto import tqdm

# Optional Ascend NPU support. Importing torch_npu monkey-patches torch so
# that ``accelerate`` will pick up the NPU backend automatically.
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

# Repo root on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_vit import train_dir, MODALITY_TO_MODEL  # noqa: E402
from src.models import get_model_transform  # noqa: E402
from src.preprocessing.feature_cache.dataset import (  # noqa: E402
    describe_transform_size,
    maybe_override_transform,
)
from src.preprocessing.feature_cache.extract import extract_shard  # noqa: E402
from src.utils.util import instantiate_from_config  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--modalities', default=None,
                   help='Comma-separated subset; defaults to config.modalities.')
    p.add_argument('--teachers', default=None,
                   help='Comma-separated subset of teacher names from the config.')
    p.add_argument('--batch-size', type=int, default=128,
                   help='Forward batch size on the accelerator (per process).')
    p.add_argument('--num-workers', type=int, default=8,
                   help='DataLoader workers per process for decode+transform.')
    p.add_argument('--autocast-dtype', default='bfloat16',
                   choices=['none', 'bfloat16', 'float16'],
                   help='Mixed-precision dtype used during teacher forward.')
    p.add_argument('--no-resume', action='store_true')
    return p.parse_args()


def load_yaml(path: str):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_teacher_with_transform(teacher_yaml_path: str, device: torch.device):
    cfg = load_yaml(teacher_yaml_path)
    model = instantiate_from_config({'target': cfg['target'], 'params': cfg.get('params', {})})
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    # transform: prefer get_model_transform via the yaml stem (e.g. unimed_b.yaml -> 'unimed_b')
    name = Path(teacher_yaml_path).stem
    transform = get_model_transform(name)
    return name, model, transform


def main():
    args = parse_args()
    # Per-rank workload is highly unbalanced (multi_modal tars are huge), so
    # ranks that finish early must wait hours at the final barrier. Bump the
    # NCCL/HCCL collective timeout from the default 30 min to 24 h.
    pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(hours=24))
    accelerator = Accelerator(kwargs_handlers=[pg_kwargs])
    device = accelerator.device

    autocast_dtype = {
        'none': None,
        'bfloat16': torch.bfloat16,
        'float16': torch.float16,
    }[args.autocast_dtype]

    cfg = load_yaml(args.config)
    output_root: str = cfg['output_root']
    spatial_teacher_name: str = cfg.get('spatial_teacher')

    cfg_modalities = list(cfg.get('modalities', list(train_dir.keys())))
    if args.modalities:
        wanted = set(args.modalities.split(','))
        cfg_modalities = [m for m in cfg_modalities if m in wanted]

    cfg_teachers = cfg['teachers']  # list of {name, config_path, modalities, extract_patch?}
    if args.teachers:
        wanted_t = set(args.teachers.split(','))
        cfg_teachers = [t for t in cfg_teachers if t['name'] in wanted_t]

    # Load teachers once on this process.
    if accelerator.is_main_process:
        print(f"Loading {len(cfg_teachers)} teachers on {device} ...")
    loaded = {}
    for t in cfg_teachers:
        tname = t['name']
        _, model, transform = load_teacher_with_transform(t['config_path'], device)
        # Offline pipeline: feed the teacher at its true native resolution
        # (e.g. curia 512), bypassing HF processors that would downsample.
        transform = maybe_override_transform(tname, transform)
        loaded[tname] = {
            'model': model,
            'transform': transform,
            'modalities': set(t.get('modalities') or cfg_modalities),
            # NOTE: cls-only mode. Patch token extraction is disabled globally;
            # we ignore yaml `extract_patch` and `spatial_teacher`. Re-enable
            # by restoring the original boolean below when patch features are
            # needed for spatial loss.
            'extract_patch': False,
            # 'extract_patch': bool(
            #     t.get('extract_patch', False)
            #     or tname == spatial_teacher_name
            # ),
        }

    # Log each teacher's effective native input resolution. The offline data
    # pipeline feeds the original PIL image straight to each teacher's
    # transform (no shared 224 intermediate), so this is the actual H, W the
    # teacher will see.
    if accelerator.is_main_process:
        print('Teacher native input resolutions (offline pipeline, original PIL -> native):')
        for tname, v in loaded.items():
            hw = describe_transform_size(v['transform'])
            hw_s = f'{hw[0]}x{hw[1]}' if hw else 'unknown (dynamic)'
            mods = sorted(v['modalities'])
            print(f"  - {tname:12s} -> {hw_s:>14s}  on modalities={mods}")

    # Iterate per modality
    total_written = 0
    t_start = time.time()
    for modality in cfg_modalities:
        tar_glob = train_dir[modality]
        all_tars = sorted(glob.glob(tar_glob))
        if not all_tars:
            if accelerator.is_main_process:
                print(f"[WARN] no tars for modality {modality}: {tar_glob}")
            continue

        # Slice across accelerator processes
        my_tars = all_tars[accelerator.process_index::accelerator.num_processes]

        # Subset of teachers for this modality
        active_teachers = {n: v for n, v in loaded.items() if modality in v['modalities']}
        if not active_teachers:
            continue

        teachers = {n: v['model'] for n, v in active_teachers.items()}
        transforms_ = {n: v['transform'] for n, v in active_teachers.items()}
        extract_patch = {n: v['extract_patch'] for n, v in active_teachers.items()}

        iterable = my_tars
        if accelerator.is_main_process:
            iterable = tqdm(
                my_tars,
                desc=f'{modality} (rank0 slice)',
                unit='tar',
                dynamic_ncols=True,
            )
        for tar_path in iterable:
            t0 = time.time()
            res = extract_shard(
                image_tar_path=tar_path,
                output_root=output_root,
                modality=modality,
                teachers=teachers,
                teacher_transforms=transforms_,
                extract_patch=extract_patch,
                device=device,
                batch_size=args.batch_size,
                resume=not args.no_resume,
                num_workers=args.num_workers,
                autocast_dtype=autocast_dtype,
                progress=accelerator.is_main_process,
                progress_desc=f'{modality}/{os.path.basename(tar_path)}',
            )
            dt = time.time() - t0
            tag = '[skip]' if res['skipped'] else f"[ok n={res['count']}]"
            print(f"  rank{accelerator.process_index} {modality} {os.path.basename(tar_path)} "
                  f"{tag} dt={dt:.1f}s -> {res['path']}")
            total_written += 0 if res['skipped'] else res['count']

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print(f"Done. wrote {total_written} samples in {time.time()-t_start:.1f}s")


if __name__ == '__main__':
    main()
