"""Offline-distillation variant of ``DistillStudent`` that exposes spatial
patch tokens and an adapter projection used for orthogonality regularisation.

We inherit from :class:`src.models.students.distill_student.DistillStudent` so that
all weights of the original online-distillation student remain compatible
(checkpoints can be loaded). Two additions:

1. ``forward()`` returns spatial patch tokens (``B, N, D``) in addition to
   the cls token and projector outputs.
2. ``spatial_adapter`` — a square ``Linear(D, D)`` projection applied to the
   student patch grid before the spatial similarity loss. The loss
   ``\|W W^T - I\|_F^2 / D^2`` is computed on this matrix during training to
   discourage collapse and encourage feature decorrelation.

The new spatial path is gated by ``enable_spatial=True`` so this module also
works as a drop-in replacement when only cls distillation is needed.
"""

from __future__ import annotations

import einops
import torch
import torch.nn as nn

from src.models.students.distill_student import DistillStudent, build_mlp




class DistillStudentOffline(DistillStudent):
    def __init__(self, enc_type, enc_config, z_channels,
                 teacher_names, teacher_output_dims,
                 spatial_dim=1024, enable_spatial=True):
        # projector
        super().__init__(enc_type, enc_config, z_channels, [], [])

        self.general_projectors = nn.ModuleDict()
        self.medical_projectors = nn.ModuleDict()

        for name, dim in zip(teacher_names, teacher_output_dims):
            proj = build_mlp(z_channels, 2048, dim)
            # ImageNet teachers go to general_projectors; others to medical.
            if name.startswith('vit'):   # imagenet
                self.general_projectors[name] = proj
            else:
                self.medical_projectors[name] = proj

        self.enable_spatial = enable_spatial
        self.spatial_dim = spatial_dim
        if enable_spatial:
            self.spatial_adapter = nn.Linear(z_channels, spatial_dim, bias=False)
            nn.init.orthogonal_(self.spatial_adapter.weight)
        else:
            self.spatial_adapter = None


    def forward(self, x):
        cls, patches = self.encoder(x)
        projections = {}
        for name, proj in self.general_projectors.items():
            projections[name] = proj(cls)
        for name, proj in self.medical_projectors.items():
            projections[name] = proj(cls)

        if self.enable_spatial and self.spatial_adapter is not None:
            adapted = self.spatial_adapter(patches)
        else:
            adapted = patches

        return {
            'cls': cls,
            'patch_tokens': patches,
            'patch_tokens_adapted': adapted,
 'projections': projections, # 
        }