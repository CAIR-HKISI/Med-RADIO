"""Cached MultiDatasetManager: loads teacher features from disk.

Yields ``(x_student, teacher_feats_per_modality, modality_labels)`` matching
the online training contract, with teacher features from caches written by
``scripts/extract_teacher_features.py``.
"""

from __future__ import annotations

import glob
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.cached_teacher_dataset import (
    PairedShardIterableDataset,
    collate_paired,
    list_shard_pairs,
)
from src.data.wds_streams import (
    MODALITY_TO_MODEL,
    get_modality_transforms,
    train_dir,
    train_num_records,
)


class CachedMultiDatasetManager:
    """Like ``MultiDatasetManager`` but reads teacher features from disk."""

    def __init__(
        self,
        dataset_names: List[str],
        feat_root: str,
        teachers_per_modality: Dict[str, List[str]],
        samples_per_dataset: int = 100000,
        seed: Optional[int] = None,
        student_model_name: str = 'vit_b_16',
        accelerator=None,
    ):
        """
        Args:
            dataset_names: e.g. ``['CT', 'MRI', 'US', 'Derm', 'Histo']``.
            feat_root: directory holding ``<modality>/X.feat.tar`` shards.
            teachers_per_modality: which teachers' cached features to load
                for each modality. Order is preserved.
            samples_per_dataset: target samples per modality per epoch.
            seed: rng seed for tar selection.
            student_model_name: passed to ``get_modality_transforms``.
            accelerator: optional ``accelerate.Accelerator`` for logging/DDP.
        """
        self.dataset_names = dataset_names
        self.feat_root = feat_root
        self.teachers_per_modality = teachers_per_modality
        self.samples_per_dataset = samples_per_dataset
        self.seed = seed if seed is not None else random.randint(0, 999999)
        self.student_model_name = student_model_name
        self.accelerator = accelerator

        self.all_pairs: Dict[str, List[Tuple[str, str]]] = {
            name: list_shard_pairs(train_dir[name], feat_root, name)
            for name in dataset_names
        }

        if self.accelerator is None or self.accelerator.is_main_process:
            print('=== CachedMultiDatasetManager ===')
            print(f'  feat_root: {feat_root}')
            print(f'  student model: {student_model_name}')
            print(f'  samples per dataset: {samples_per_dataset}')
            print(f'  seed: {self.seed}')
            for name in dataset_names:
                n_pairs = len(self.all_pairs[name])
                tlist = teachers_per_modality.get(name, [])
                print(
                    f'  {name}: {n_pairs} cached shards, '
                    f'teachers={tlist}'
                )

    # ------------------------------------------------------------------
    # public API: mirrors ``MultiDatasetManager.get_combined_loader``.
    # ------------------------------------------------------------------
    def get_combined_loader(
        self,
        epoch: int,
        size: int,
        batch_size: int,
        num_workers: int,
        is_pretrain: bool = True,
    ):
        rng = np.random.RandomState(self.seed + epoch)

        ngpu = int(os.getenv('WORLD_SIZE', '1'))
        rank = int(os.getenv('RANK', '0'))
        global_batch_size = batch_size * ngpu
        unified_num_batches = self.samples_per_dataset // global_batch_size

        if self.accelerator is None or self.accelerator.is_main_process:
            print(f'\n=== [cached] Epoch {epoch}: sampling ===')
            print(
                f'  unified_num_batches={unified_num_batches} '
                f'(bs={batch_size}, ngpu={ngpu})'
            )

        loaders: Dict[str, Tuple[DataLoader, int]] = {}
        student_transform = get_modality_transforms(
            self.student_model_name, size, is_pretrain
        )

        for name in self.dataset_names:
            pairs_all = self.all_pairs[name]
            if not pairs_all:
                raise FileNotFoundError(
                    f'No cached shards for modality {name} under {self.feat_root}'
                )

            avg_per_tar = train_num_records.get(name, 1) / max(1, len(pairs_all))
            num_pairs = max(1, min(
                int(np.ceil(self.samples_per_dataset / max(1.0, avg_per_tar))),
                len(pairs_all),
            ))
            idx = rng.choice(len(pairs_all), size=num_pairs, replace=False)
            selected = [pairs_all[i] for i in idx]

            # DDP slice across ranks.
            if ngpu > 1:
                selected = selected[rank::ngpu]
                if not selected:
                    # fallback: reuse the global list to avoid an empty rank.
                    selected = [pairs_all[rank % len(pairs_all)]]

            if self.accelerator is None or self.accelerator.is_main_process:
                print(
                    f'  {name}: {num_pairs}/{len(pairs_all)} pairs '
                    f'-> rank0 sees {len(selected)}'
                )

            ds = PairedShardIterableDataset(
                shard_pairs=selected,
                teacher_names=self.teachers_per_modality.get(name, []),
                student_transform=student_transform,
                modality=name,
                cycle=True,
            )
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=is_pretrain,
                collate_fn=collate_paired,
                drop_last=True,
            )
            loaders[name] = (loader, unified_num_batches)

        dataset_names = list(loaders.keys())
        only_loaders = [ld for ld, _ in loaders.values()]

        def combined_iterator():
            iters = [iter(ld) for ld in only_loaders]
            for _ in range(unified_num_batches):
                all_x_enc: List[torch.Tensor] = []
                all_teacher_feats: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
                modality_labels: List[str] = []
                done = False
                for name, it in zip(dataset_names, iters):
                    try:
                        batch = next(it)
                    except StopIteration:
                        done = True
                        break
                    all_x_enc.append(batch['image_student'])
                    all_teacher_feats[name] = batch['teacher_feats']
                    modality_labels.extend([name] * batch['image_student'].shape[0])
                if done:
                    return
                x_enc = torch.cat(all_x_enc, dim=0)
                yield x_enc, all_teacher_feats, modality_labels

        return combined_iterator(), unified_num_batches, dataset_names
