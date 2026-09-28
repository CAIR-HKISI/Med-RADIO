"""Offline data pipeline for teacher-feature extraction.

Design contract (different from the online ``data_vit`` pipeline):

* The online pipeline (``src/data/data_vit.py``) feeds a single 224x224 tensor
  to BOTH the student and the teacher; teachers like UniMed (336) or
  CheXFound (512) then upsample it inside their forward pass. That is the
  right tradeoff for distillation throughput, but for offline cache extraction
  it is lossy: a 800x600 source image goes 800x600 -> 224 -> 336.

* This offline pipeline is per-teacher: each teacher receives the **original
  PIL image** straight from the WebDataset tar, and its own transform decides
  the native input size (UniMed -> 336, URFM/GPFM -> 224, CheXFound -> 512,
  Curia -> HF AutoImageProcessor default). No shared 224 intermediate.

The public surface is intentionally tiny:
    - ``iter_image_tar``        : PIL iterator over a wds image tar.
    - ``OfflineTeacherDataset`` : IterableDataset that yields per-sample dict
                                  of teacher_name -> transformed tensor.
    - ``shard_collate``         : collate fn aware of HF-processor dict outputs.
    - ``describe_transform_size``: best-effort native-resolution probe used
                                  for startup logging only.
"""

from __future__ import annotations

import os
import tarfile
from io import BytesIO
from typing import Callable, Dict, Optional, Tuple

import torch
from PIL import Image, ImageFile

from .cache_writer import sha1_short

# Some upstream tars contain truncated JPEGs; keep behavior consistent with
# the online pipeline (data_vit sets the same flag).
ImageFile.LOAD_TRUNCATED_IMAGES = True


_IMAGE_EXTS = {'jpg', 'jpeg', 'png', 'webp', 'bmp'}


def iter_image_tar(path: str):
    """Yield ``(key, raw_bytes, PIL.Image RGB)`` per sample from a wds tar.

    Mirrors ``wds.tarfile_to_samples`` + ``wds.decode('pilrgb')`` semantics
    but keeps the original bytes around so we can hash them. The PIL image
    is returned at its **source resolution** — no resize is performed here.
    """
    with tarfile.open(path, 'r') as tarf:
        members = sorted(tarf.getmembers(), key=lambda m: m.name)
        for m in members:
            if not m.isfile():
                continue
            base, ext = os.path.splitext(m.name)
            ext = ext.lower().lstrip('.')
            if ext not in _IMAGE_EXTS:
                continue
            f = tarf.extractfile(m)
            if f is None:
                continue
            raw = f.read()
            try:
                img = Image.open(BytesIO(raw)).convert('RGB')
            except Exception:
                continue
            yield base, raw, img


class OfflineTeacherDataset(torch.utils.data.IterableDataset):
    """Per-tar iterable: original PIL -> per-teacher native-resolution tensor.

    Yields ``(key, sha1_short, {teacher_name: transformed_tensor_or_dict})``.
    The transform for each teacher is applied independently to the same
    original PIL image, so each teacher sees the lossless source pixels at
    its own native input size.
    """

    def __init__(self, tar_path: str, teacher_transforms: Dict[str, Callable]):
        super().__init__()
        self.tar_path = tar_path
        self.teacher_transforms = teacher_transforms

    def __iter__(self):
        for key, raw, img in iter_image_tar(self.tar_path):
            tensors = {tn: tf(img) for tn, tf in self.teacher_transforms.items()}
            yield key, sha1_short(raw), tensors


def shard_collate(batch):
    """Collate teacher outputs that may be tensors OR HF processor dicts."""
    keys = [b[0] for b in batch]
    hashes = [b[1] for b in batch]
    tnames = list(batch[0][2].keys())
    stacked: Dict[str, object] = {}
    for tn in tnames:
        sample0 = batch[0][2][tn]
        if isinstance(sample0, dict):  # e.g. HF AutoImageProcessor BatchFeature
            merged = {}
            for k in sample0.keys():
                merged[k] = torch.cat([b[2][tn][k] for b in batch], dim=0)
            stacked[tn] = merged
        elif isinstance(sample0, torch.Tensor):
            if sample0.dim() == 4:
                stacked[tn] = torch.cat([b[2][tn] for b in batch], dim=0)
            else:
                stacked[tn] = torch.stack([b[2][tn] for b in batch], dim=0)
        else:
            raise TypeError(f'Unsupported transform output type: {type(sample0)}')
    return keys, hashes, stacked


# ---------------------------------------------------------------------------
# Per-teacher offline transform overrides.
#
# Some teachers ship an HF AutoImageProcessor that downsamples below the
# model's true native resolution (the model then upsamples internally during
# forward). For an offline cache we want native-resolution feeds, no double
# resizing. Listed below are the explicit native sizes we feed:
#
#     unimed   -> 336x336   (its own torchvision Resize already does this)
#     urfm     -> 224x224   (already correct)
#     gpfm     -> 224x224   (already correct)
#     curia    -> 512x512   (model expects 512; HF processor default is
#                            smaller, so we bypass it with a torchvision
#                            pipeline that goes original PIL -> 512x512 RGB
#                            float tensor; the model handles RGB->grayscale
#                            internally).
#
# Add new overrides here as needed; missing teachers fall through to the
# transform returned by ``get_model_transform``.
# ---------------------------------------------------------------------------
NATIVE_RES_OVERRIDES: Dict[str, Tuple[int, int]] = {
    'curia': (512, 512),
}


def _build_native_resize_transform(size_hw: Tuple[int, int]) -> Callable:
    import torchvision.transforms as T
    from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    return T.Compose([
        T.Resize(size_hw, interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def maybe_override_transform(name: str, original: Callable) -> Callable:
    """Return a native-res transform if ``name`` is in NATIVE_RES_OVERRIDES."""
    hw = NATIVE_RES_OVERRIDES.get(name)
    if hw is None:
        return original
    return _build_native_resize_transform(hw)


def describe_transform_size(transform: Callable) -> Optional[Tuple[int, int]]:
    """Best-effort probe of a teacher transform's native input (H, W).

    Used purely for startup logging; returns None when the transform's size
    cannot be inferred statically (e.g. exotic HF processors). Supports:
      * torchvision ``Compose`` containing a ``Resize``.
      * HuggingFace ``AutoImageProcessor`` with ``.size`` dict.
    """
    # HuggingFace processor
    size = getattr(transform, 'size', None)
    if isinstance(size, dict):
        if 'height' in size and 'width' in size:
            return int(size['height']), int(size['width'])
        if 'shortest_edge' in size:
            v = int(size['shortest_edge'])
            return v, v
    # torchvision Compose
    inner = getattr(transform, 'transforms', None)
    if inner is not None:
        for t in inner:
            if t.__class__.__name__ == 'Resize':
                s = getattr(t, 'size', None)
                if isinstance(s, (tuple, list)) and len(s) >= 2:
                    return int(s[0]), int(s[1])
                if isinstance(s, int):
                    return s, s
    return None
