"""Main extraction loop: reads original WebDataset image tars, runs each teacher
on the same image (with the teacher-specific transform), writes a parallel
feature shard whose tar name and sample keys mirror the source image tar.

Alignment guarantees enforced here:
- Output shard name is derived deterministically from the source tar name so
  an image tar `MRI_000.tar` always pairs with `MRI_000.feat.tar`.
- Each sample writes `__key__.txt` (= original wds key) and `imghash.txt`
  (= sha1[:16] of the raw jpg bytes) for runtime cross-checks.
- We iterate the source tar in its native order (no shuffling).

This is intentionally a single-file driver — call `extract_shard` per image
tar.  Multi-GPU sharding is handled by the calling script which slices the tar
list across processes (no shared writer state).
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .cache_writer import (
    ShardWriter,
    check_existing_shard,
    tensor_to_bf16_bytes,
)
from .dataset import OfflineTeacherDataset, shard_collate
from .teacher_adapters import build_adapter, TeacherFeatureAdapter


def derive_feat_shard_path(image_tar_path: str, output_root: str, modality: str) -> str:
    """`/.../MRI_000.tar` -> `<output_root>/<modality>/MRI_000.feat.tar`."""
    stem = os.path.basename(image_tar_path)
    if stem.endswith('.tar'):
        stem = stem[:-4]
    out_dir = os.path.join(output_root, modality)
    return os.path.join(out_dir, f"{stem}.feat.tar")


@torch.no_grad()
def extract_shard(
    image_tar_path: str,
    output_root: str,
    modality: str,
    teachers: Dict[str, nn.Module],
    teacher_transforms: Dict[str, Callable],
    extract_patch: Dict[str, bool],
    device: torch.device,
    batch_size: int = 32,
    resume: bool = True,
    expected_keys: Optional[List[str]] = None,
    num_workers: int = 4,
    autocast_dtype: Optional[torch.dtype] = None,
    progress: bool = True,
    progress_desc: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract features for one image tar into one feature tar.

    Args:
        image_tar_path: source wds tar.
        output_root: feature cache root.
        modality: e.g. 'CT' / 'MRI'; sub-folder under output_root.
        teachers: name -> nn.Module (already on device, eval).
        teacher_transforms: name -> PIL->Tensor transform.
        extract_patch: name -> bool, whether to also save patch_tokens.
        device: NPU/GPU/CPU device for teacher forward.
        batch_size: forward batch size (per process).
        resume: skip shard if already complete.
        expected_keys: tar member suffixes that must appear (for resume probe).
        num_workers: DataLoader workers for parallel decode+transform.
        autocast_dtype: if set (e.g. torch.bfloat16), forward under autocast.
    """
    out_path = derive_feat_shard_path(image_tar_path, output_root, modality)

    if resume:
        keys_for_probe = expected_keys or [f"cls.{n}.npy" for n in teachers.keys()]
        ok, _counts = check_existing_shard(out_path, keys_for_probe)
        if ok and os.path.exists(out_path):
            return {'path': out_path, 'skipped': True, 'count': 0}

    adapters: Dict[str, TeacherFeatureAdapter] = {
        name: build_adapter(t, extract_patch=extract_patch.get(name, False))
        for name, t in teachers.items()
    }

    # Prefetched (decode + transform) batches via a DataLoader.
    # NOTE: lossless offline pipeline -- each teacher transform is applied
    # directly to the original PIL image (no shared 224 intermediate). See
    # ``feature_cache/dataset.py`` for the contract.
    ds = OfflineTeacherDataset(image_tar_path, teacher_transforms)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=shard_collate,
        pin_memory=True,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=False,
    )

    autocast_device_type = None
    if autocast_dtype is not None:
        if hasattr(torch, 'npu') and getattr(torch.npu, 'is_available', lambda: False)():
            autocast_device_type = 'npu'
        elif torch.cuda.is_available():
            autocast_device_type = 'cuda'

    n_written = 0
    pbar = None
    if progress:
        pbar = tqdm(
            total=None,
            desc=progress_desc or os.path.basename(image_tar_path),
            unit='img',
            unit_scale=True,
            leave=False,
            dynamic_ncols=True,
        )
    with ShardWriter(out_path) as writer:
        for keys, hashes, stacked in loader:
            per_sample_members: List[Dict[str, bytes]] = [{} for _ in keys]
            for tname in teachers.keys():
                x = stacked[tname]
                if isinstance(x, dict):
                    x = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                         for k, v in x.items()}
                else:
                    x = x.to(device, non_blocking=True)

                if autocast_device_type is not None:
                    with torch.autocast(device_type=autocast_device_type,
                                        dtype=autocast_dtype):
                        out = adapters[tname](x)
                else:
                    out = adapters[tname](x)

                cls = out['cls_token']
                for i in range(len(keys)):
                    per_sample_members[i][f"cls.{tname}.npy"] = (
                        tensor_to_bf16_bytes(cls[i])
                    )
                if 'patch_tokens' in out:
                    patch = out['patch_tokens']
                    for i in range(len(keys)):
                        per_sample_members[i][f"patch.{tname}.npy"] = (
                            tensor_to_bf16_bytes(patch[i])
                        )

            for k, h, members in zip(keys, hashes, per_sample_members):
                members['__key__.txt'] = k.encode('utf-8')
                members['imghash.txt'] = h.encode('utf-8')
                writer.add_sample(k, members)
                n_written += 1
            if pbar is not None:
                pbar.update(len(keys))

    if pbar is not None:
        pbar.close()
    return {'path': out_path, 'skipped': False, 'count': n_written}
