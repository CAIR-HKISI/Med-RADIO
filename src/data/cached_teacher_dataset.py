"""Paired image+feature tar reader for offline distillation.

Cache layout (set by ``src/preprocessing/feature_cache/extract.py``):

    image tar  : <data_root>/<glob>/X.tar               (raw JPEG samples)
    feat  tar  : <feat_root>/<modality>/X.feat.tar      (per-sample npy)

Both tars share the same shard stem ``X``, the same WebDataset key per sample
(file stem inside each tar), and the same key ordering (extract.py iterates
the image tar in order and writes feat members in lockstep -> ShardWriter
preserves order).

We join them by reading both tars in parallel and zipping samples one-to-one.
Each yielded item is asserted to have matching keys and matching
``__key__.txt``. Optional ``imghash.txt`` validation is supported but mostly
informational because the cached hash is over raw JPEG bytes while the
training side only has the decoded PIL.

Per-tar (shard-level) DDP split is performed at the manager level; this
module only handles worker-level split inside an IterableDataset.
"""

from __future__ import annotations

import glob
import io
import os
import tarfile
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import torch
from PIL import Image

from src.preprocessing.feature_cache.cache_writer import bytes_to_bf16_tensor


def _split_member_name(name: str) -> Tuple[str, str]:
    base = os.path.basename(name)
    dot = base.find('.')
    if dot < 0:
        return base, ''
    return base[:dot], base[dot + 1:]


def _iter_tar_grouped(path: str) -> Iterator[Tuple[str, Dict[str, bytes]]]:
    """Yield ``(key, {suffix: bytes})`` groups from a tar in stored order."""
    with tarfile.open(path, mode='r|*') as tf:
        cur_key: Optional[str] = None
        cur: Dict[str, bytes] = {}
        for ti in tf:
            if not ti.isfile():
                continue
            key, suffix = _split_member_name(ti.name)
            if cur_key is None:
                cur_key = key
            if key != cur_key:
                yield cur_key, cur
                cur_key, cur = key, {}
            f = tf.extractfile(ti)
            if f is None:
                continue
            cur[suffix] = f.read()
        if cur_key is not None and cur:
            yield cur_key, cur


def _feat_path_for_image_tar(image_tar: str, feat_root: str, modality: str) -> str:
    stem = os.path.basename(image_tar)
    if stem.endswith('.tar'):
        stem = stem[:-4]
    return os.path.join(feat_root, modality, f"{stem}.feat.tar")


# def iter_paired_shard(
#     image_tar: str,
#     feat_tar: str,
#     *,
#     teacher_names: Iterable[str],
#     student_transform: Callable,
#     modality: str,
# ) -> Iterator[Dict]:
#     """Yield per-sample dicts joining image tar and feature tar.

#     Output dict::

#         {
#           '__key__': str,
#           'image_student': Tensor (3, H, W),  # student augmentation applied
#           'teacher_feats': {tname: {'cls': T, 'patch'?: T}},
#           'modality': str,
#         }
#     """
#     teacher_names = list(teacher_names)
#     img_iter = _iter_tar_grouped(image_tar)
#     feat_iter = _iter_tar_grouped(feat_tar)

#     for (img_key, img_members), (feat_key, feat_members) in zip(img_iter, feat_iter):
#         if img_key != feat_key:
#             raise RuntimeError(
#                 f"[align] key mismatch shard={os.path.basename(image_tar)} "
#                 f"image={img_key!r} feat={feat_key!r}"
#             )
#         kt = feat_members.get('__key__.txt')
#         if kt is not None:
#             kts = kt.decode('utf-8').strip()
#             if kts != img_key:
#                 raise RuntimeError(
#                     f"[align] __key__.txt mismatch in {image_tar}: "
#                     f"tar key {img_key!r} vs cached {kts!r}"
#                 )
#         # Image bytes (jpg/jpeg/png/webp).
#         jpg_bytes: Optional[bytes] = None
#         for k in ('jpg', 'jpeg', 'png', 'webp'):
#             if k in img_members:
#                 jpg_bytes = img_members[k]
#                 break
#         if jpg_bytes is None:
#             continue
#         pil = Image.open(io.BytesIO(jpg_bytes)).convert('RGB')

#         tfeats: Dict[str, Dict[str, torch.Tensor]] = {}
#         for tname in teacher_names:
#             cls_b = feat_members.get(f'cls.{tname}.npy')
#             if cls_b is None:
#                 continue
#             entry: Dict[str, torch.Tensor] = {'cls': bytes_to_bf16_tensor(cls_b)}
#             patch_b = feat_members.get(f'patch.{tname}.npy')
#             if patch_b is not None:
#                 entry['patch'] = bytes_to_bf16_tensor(patch_b)
#             tfeats[tname] = entry

#         yield {
#             '__key__': img_key,
#             'image_student': student_transform(pil),
#             'teacher_feats': tfeats,
#             'modality': modality,
#         }

def iter_paired_shard(
    image_tar: str,
    feat_tar: str,
    *,
    teacher_names: Iterable[str],
    student_transform: Callable,
    modality: str,
) -> Iterator[Dict]:
    """Yield per-sample dicts joining image tar and feature tar.

    TEMPORARY: uses dict-lookup alignment instead of strict order-based zip.
    This tolerates missing/damaged samples in the feature tar (which may have
    been skipped during offline extraction). Samples missing features are
    silently dropped (student won't see them).
    """
    teacher_names = list(teacher_names)

    # Group feature samples by key.
    feat_dict: Dict[str, Dict[str, bytes]] = {}
    for key, members in _iter_tar_grouped(feat_tar):
        feat_dict[key] = members

    # Align each image sample with its cached features by key.
    for img_key, img_members in _iter_tar_grouped(image_tar):
        feat_members = feat_dict.get(img_key)
        if feat_members is None:
            # Image has no matching feature entry; skip.
            continue

        # Optional integrity check via __key__.txt
        kt = feat_members.get('__key__.txt')
        if kt is not None:
            kts = kt.decode('utf-8').strip()
            if kts != img_key:
                raise RuntimeError(
                    f"[align] __key__.txt mismatch in {image_tar}: "
                    f"tar key {img_key!r} vs cached {kts!r}"
                )

        jpg_bytes: Optional[bytes] = None
        for k in ('jpg', 'jpeg', 'png', 'webp'):
            if k in img_members:
                jpg_bytes = img_members[k]
                break
        if jpg_bytes is None:
            continue

        pil = Image.open(io.BytesIO(jpg_bytes)).convert('RGB')

        tfeats: Dict[str, Dict[str, torch.Tensor]] = {}
        for tname in teacher_names:
            cls_b = feat_members.get(f'cls.{tname}.npy')
            if cls_b is None:
                continue
            entry: Dict[str, torch.Tensor] = {
                'cls': bytes_to_bf16_tensor(cls_b)
            }
            patch_b = feat_members.get(f'patch.{tname}.npy')
            if patch_b is not None:
                entry['patch'] = bytes_to_bf16_tensor(patch_b)
            tfeats[tname] = entry

        yield {
            '__key__': img_key,
            'image_student': student_transform(pil),
            'teacher_feats': tfeats,
            'modality': modality,
        }

def collate_paired(batch: List[Dict]) -> Dict:
    images = torch.stack([b['image_student'] for b in batch], dim=0)
    keys = [b['__key__'] for b in batch]
    modalities = [b['modality'] for b in batch]
    teacher_names = sorted({k for b in batch for k in b['teacher_feats'].keys()})
    teacher_feats: Dict[str, Dict[str, torch.Tensor]] = {}
    for tn in teacher_names:
        if not all(tn in b['teacher_feats'] for b in batch):
            continue
        cls = torch.stack([b['teacher_feats'][tn]['cls'] for b in batch], dim=0)
        entry: Dict[str, torch.Tensor] = {'cls': cls}
        if all('patch' in b['teacher_feats'][tn] for b in batch):
            entry['patch'] = torch.stack(
                [b['teacher_feats'][tn]['patch'] for b in batch], dim=0
            )
        teacher_feats[tn] = entry
    return {
        'image_student': images,
        '__key__': keys,
        'modality': modalities,
        'teacher_feats': teacher_feats,
    }


class PairedShardIterableDataset(torch.utils.data.IterableDataset):
    """Walks a list of (image_tar, feat_tar) shard pairs.

    Distributed semantics: the caller pre-slices the shard list across DDP
    ranks. We only handle worker-level split here. The dataset cycles
    forever; the consumer caps at ``num_batches`` per epoch.
    """

    def __init__(
        self,
        shard_pairs: List[Tuple[str, str]],
        teacher_names: List[str],
        student_transform: Callable,
        modality: str,
        cycle: bool = True,
    ):
        super().__init__()
        self.shard_pairs = shard_pairs
        self.teacher_names = teacher_names
        self.student_transform = student_transform
        self.modality = modality
        self.cycle = cycle

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        pairs = self.shard_pairs
        if wi is not None and wi.num_workers > 1:
            pairs = pairs[wi.id::wi.num_workers]
        if not pairs:
            return
        while True:
            for img_tar, feat_tar in pairs:
                yield from iter_paired_shard(
                    img_tar,
                    feat_tar,
                    teacher_names=self.teacher_names,
                    student_transform=self.student_transform,
                    modality=self.modality,
                )
            if not self.cycle:
                return


def list_shard_pairs(
    image_tar_glob: str, feat_root: str, modality: str
) -> List[Tuple[str, str]]:
    """Return ``[(image_tar, feat_tar), ...]`` for shards that have both."""
    pairs: List[Tuple[str, str]] = []
    for img in sorted(glob.glob(image_tar_glob)):
        feat = _feat_path_for_image_tar(img, feat_root, modality)
        if os.path.exists(feat):
            pairs.append((img, feat))
    return pairs

