"""Scan output feature shards for missing fields. Writes `missing.json`."""

from __future__ import annotations

import glob
import json
import os
import tarfile
from collections import defaultdict
from typing import Dict, List


def scan_shard(path: str) -> Dict[str, set]:
    """Return per-suffix set of sample keys present in the shard."""
    out: Dict[str, set] = defaultdict(set)
    with tarfile.open(path, 'r') as tarf:
        for m in tarf.getmembers():
            if not m.isfile():
                continue
            # name = "{key}.{suffix}"
            stem = m.name
            # strip last 2 dots? names look like "abc.cls.unimed_b.npy" so we
            # must split on the FIRST dot to get the key
            if '.' not in stem:
                continue
            key, suffix = stem.split('.', 1)
            out[suffix].add(key)
    return out


def check_directory(
    output_root: str,
    expected_suffixes: List[str],
    glob_pattern: str = '**/*.feat.tar',
) -> Dict[str, list]:
    """For each shard, check that every key has all expected suffixes.

    Returns dict shard_path -> list of missing (key, suffix) pairs.
    """
    report: Dict[str, list] = {}
    for path in sorted(glob.glob(os.path.join(output_root, glob_pattern), recursive=True)):
        try:
            present = scan_shard(path)
        except tarfile.TarError as e:
            report[path] = [{'tar_error': str(e)}]
            continue
        all_keys = set()
        for s in expected_suffixes:
            all_keys |= present.get(s, set())
        missing = []
        for k in sorted(all_keys):
            for s in expected_suffixes:
                if k not in present.get(s, set()):
                    missing.append((k, s))
        if missing:
            report[path] = missing
    return report


def write_report(report: Dict[str, list], dst_path: str) -> None:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with open(dst_path, 'w') as f:
        json.dump(report, f, indent=2)
