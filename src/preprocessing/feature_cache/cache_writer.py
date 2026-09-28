"""Tar shard writer for cached teacher features.

Layout for each sample written to a shard tar:
    {key}.cls.{teacher}.npy        (D_t,)        bf16  -- always for cls teachers
    {key}.patch.{teacher}.npy      (N_t, D_t)    bf16  -- only when requested
    {key}.__key__.txt              str           -- assertion against image tar key
    {key}.imghash.txt              str (sha1[:16])  -- against raw image bytes

We mirror the conventions of
`teacher_stats/theia/src/theia/preprocessing/feature_extraction_core/webdataset_utils.py`:
- shard integrity probe via `check_existing_shard`
- per-key counts for resume
"""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# integrity probe (mirrors theia.preprocessing.feature_extraction_core.webdataset_utils)
# ---------------------------------------------------------------------------

def check_existing_shard(path: str, keys: Iterable[str]) -> Tuple[int, Dict[str, int]]:
    """Return (ok, count_per_key). ok=1 if tar opens cleanly, else 0."""
    keys = list(keys)
    counts = {k: 0 for k in keys}
    if not os.path.exists(path):
        return 0, counts
    try:
        with tarfile.open(path, 'r') as tarf:
            for m in sorted(tarf.getmembers(), key=lambda x: x.name):
                for k in keys:
                    if k in m.name:
                        counts[k] += 1
        return 1, counts
    except tarfile.TarError:
        return 0, counts


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def sha1_short(raw: bytes, n: int = 16) -> str:
    return hashlib.sha1(raw).hexdigest()[:n]


def tensor_to_bf16_bytes(t: torch.Tensor) -> bytes:
    """Save bf16 tensor as .npy bytes via float32 view (numpy lacks bf16)."""
    arr = t.detach().to(torch.bfloat16).cpu().contiguous()
    # numpy can't represent bfloat16 — save the underlying uint16 view plus a
    # marker file so the loader can recover the dtype.
    u16 = arr.view(torch.uint16).numpy()
    buf = io.BytesIO()
    # Dictionary npz with shape & marker
    np.savez(
        buf,
        data=u16,
        shape=np.asarray(arr.shape, dtype=np.int64),
        dtype=np.asarray([ord('b'), ord('f'), ord('1'), ord('6')], dtype=np.int8),
    )
    return buf.getvalue()


def bytes_to_bf16_tensor(b: bytes) -> torch.Tensor:
    with io.BytesIO(b) as buf:
        z = np.load(buf, allow_pickle=False)
        u16 = z['data']
        shape = tuple(int(x) for x in z['shape'])
    t = torch.from_numpy(u16.copy()).view(torch.bfloat16).reshape(shape)
    return t


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------

class ShardWriter:
    """Stream samples into a tar shard. Use as a context manager.

    Sample = dict of {member_suffix: bytes-or-tensor-or-str}, plus a `__key__`.
    Suffix examples: 'cls.unimed_b.npy', 'patch.unimed_b.npy', 'imghash.txt'.
    """

    def __init__(self, path: str):
        self.path = path
        self._tarf: Optional[tarfile.TarFile] = None
        self.count = 0

    def __enter__(self) -> 'ShardWriter':
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._tarf = tarfile.open(self.path + '.tmp', 'w')
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._tarf is not None:
            self._tarf.close()
            self._tarf = None
        if exc_type is None:
            os.replace(self.path + '.tmp', self.path)
        else:
            try:
                os.remove(self.path + '.tmp')
            except OSError:
                pass

    def add_member(self, name: str, payload: bytes) -> None:
        assert self._tarf is not None
        info = tarfile.TarInfo(name=name)
        info.size = len(payload)
        self._tarf.addfile(info, io.BytesIO(payload))

    def add_sample(self, key: str, members: Dict[str, bytes]) -> None:
        for suffix, payload in members.items():
            self.add_member(f"{key}.{suffix}", payload)
        self.count += 1
