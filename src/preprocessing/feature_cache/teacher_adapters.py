"""Adapt heterogeneous teacher modules to a uniform `(cls_token, patch_tokens)` API.

Most teachers in `src/models/teachers/*.py` discard `patch_tokens` from their
`forward()` and only return `cls_token`. For offline feature caching we need
both, so each adapter intercepts the teacher's internal encoder.

Convention:
    adapter(teacher, x) -> dict with required keys:
        - 'cls_token': (B, D_t)
        - 'patch_tokens' (optional, only when needed): (B, N_t, D_t)
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class TeacherFeatureAdapter:
    """Wraps a teacher module to extract cls + patch tokens uniformly.

    `extract_patch=True` is required for the spatial teacher (and any teacher we
    want patch-level supervision from). For pure cls teachers leave it False to
    skip the (potentially heavier) patch path.
    """

    def __init__(
        self,
        teacher: nn.Module,
        teacher_cls_name: str,
        extract_patch: bool = False,
    ):
        self.teacher = teacher
        self.teacher_cls_name = teacher_cls_name
        self.extract_patch = extract_patch

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        name = self.teacher_cls_name
        teacher = self.teacher

        # === open_clip-style visual encoders that natively return (cls, patch) ===
        # UniMed / MRICLIP / MRCLIP / BiomedCLIP / PubMedCLIP / BMCACLIP / PMCCLIP / UnimedB / Unimed
        if name in {
            'UniMed', 'MRICLIP', 'MRCLIP', 'BiomedCLIP', 'PubMedCLIP',
            'BMCACLIP', 'PMCCLIP', 'EyeCLIP', 'USCLIP',
        }:
            cls_token, patch_tokens = teacher.encoder(x)
            out = {'cls_token': cls_token.float()}
            if self.extract_patch:
                out['patch_tokens'] = patch_tokens.float()
            return out

        # === Fallback: just call forward() for cls; no patch_tokens ===
        # Used for teachers that only need cls supervision.
        if self.extract_patch:
            # If patch is requested but adapter doesn't know how, raise loudly.
            raise NotImplementedError(
                f"extract_patch=True is not supported for teacher '{name}'. "
                f"Add a branch in TeacherFeatureAdapter.__call__."
            )
        out = teacher(x)
        if isinstance(out, tuple):
            out = out[0]
        if isinstance(out, dict):
            out = out.get('feat', out.get('cls'))
        return {'cls_token': out.float()}


def build_adapter(
    teacher: nn.Module,
    extract_patch: bool = False,
) -> TeacherFeatureAdapter:
    return TeacherFeatureAdapter(
        teacher=teacher,
        teacher_cls_name=type(teacher).__name__,
        extract_patch=extract_patch,
    )
