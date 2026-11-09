#!/usr/bin/env python3
"""Verify the CMP9783 DVS Gesture teaching release before use."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


EXPECTED_SHAPE = (40, 2, 64, 64)
EXPECTED_PARTICIPANTS = {
    "train": {f"{i:02d}" for i in range(1, 19)},
    "validation": {f"{i:02d}" for i in range(19, 24)},
    "test": {f"{i:02d}" for i in range(24, 30)},
}
EXPECTED_TARGETS = set(range(11))
REQUIRED_COLUMNS = {
    "sample_id", "participant_id", "split", "target", "class_name", "tensor_path", "tensor_shape",
    "tensor_dtype", "sha256",
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def fail(message: str) -> None:
    print(f"FAILED: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    data_dir = args.data_dir.resolve()
    manifest = args.manifest.resolve()
    if not data_dir.is_dir():
        fail(f"data directory not found: {data_dir}")
    if not manifest.is_file():
        fail(f"manifest not found: {manifest}")
    package_manifest = manifest.parent / "package_manifest.json"
    scaling_file = manifest.parent / "scaling.json"
    required_files = [package_manifest, scaling_file, manifest]
    if any(not path.is_file() for path in required_files):
        fail("one or more required package files are missing")
    print("[OK] all required files found")

    provenance = json.loads(package_manifest.read_text(encoding="utf-8"))
    if provenance.get("manifest_sha256") != digest(manifest):
        fail("manifest checksum does not match package_manifest.json")
    if provenance.get("scaling_sha256") != digest(scaling_file):
        fail("scaling checksum does not match package_manifest.json")

    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            fail(f"manifest columns are incomplete; required: {sorted(REQUIRED_COLUMNS)}")
        rows = list(reader)
    if not rows:
        fail("manifest contains no samples")

    sample_ids = [row["sample_id"] for row in rows]
    duplicate_ids = [key for key, count in Counter(sample_ids).items() if count > 1]
    if duplicate_ids:
        fail(f"duplicate sample identifiers found: {duplicate_ids[:5]}")

    observed_participants = defaultdict(set)
    observed_targets = defaultdict(set)
    files_seen = set()
    expected_root = data_dir.resolve()
    for index, row in enumerate(rows, start=1):
        split = row["split"]
        if split not in EXPECTED_PARTICIPANTS:
            fail(f"invalid split in row {index}: {split}")
        participant = row["participant_id"].zfill(2)
        target = int(row["target"])
        observed_participants[split].add(participant)
        observed_targets[split].add(target)
        candidate = (data_dir / row["tensor_path"]).resolve()
        try:
            candidate.relative_to(expected_root)
        except ValueError:
            fail(f"unsafe tensor path in row {index}: {row['tensor_path']}")
        if candidate in files_seen:
            fail(f"tensor file is referenced more than once: {candidate.name}")
        files_seen.add(candidate)
        if not candidate.is_file():
            fail(f"tensor file is missing: {candidate}")
        if digest(candidate) != row["sha256"]:
            fail(f"checksum mismatch: {candidate.name}")
        try:
            with np.load(candidate, allow_pickle=False) as loaded:
                tensor = loaded["tensor"]
                stored_target = int(loaded["target"])
                stored_participant = int(loaded["participant_id"])
                stored_sample_id = str(loaded["sample_id"])
        except Exception as exc:
            fail(f"cannot read {candidate.name}: {exc}")
        if tensor.shape != EXPECTED_SHAPE:
            fail(f"wrong tensor shape in {candidate.name}: {tensor.shape}")
        if tensor.dtype != np.float32:
            fail(f"wrong tensor dtype in {candidate.name}: {tensor.dtype}")
        if not np.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
            fail(f"invalid or out-of-range tensor values in {candidate.name}")
        if stored_target != target or stored_participant != int(participant) or stored_sample_id != row["sample_id"]:
            fail(f"embedded metadata mismatch in {candidate.name}")

    extra_npz = set(data_dir.rglob("*.npz")) - files_seen
    if extra_npz:
        fail(f"unlisted tensor files found, for example: {next(iter(extra_npz)).name}")
    if len(rows) != provenance.get("samples"):
        fail(f"sample count differs from package manifest: {len(rows)}")
    print(f"[OK] file checksums passed for {len(rows)} samples")

    for split, expected in EXPECTED_PARTICIPANTS.items():
        if observed_participants[split] != expected:
            missing = sorted(expected - observed_participants[split])
            unexpected = sorted(observed_participants[split] - expected)
            fail(f"participant mismatch in {split}; missing={missing}, unexpected={unexpected}")
        if observed_targets[split] != EXPECTED_TARGETS:
            fail(f"not all 11 gesture classes are present in {split}")
    print("[OK] 11 gesture classes present in each partition")
    print("[OK] training participants 01-18")
    print("[OK] validation participants 19-23")
    print("[OK] test participants 24-29")

    ownership = {}
    for split, participants in observed_participants.items():
        for participant in participants:
            if participant in ownership:
                fail(f"participant {participant} occurs in both {ownership[participant]} and {split}")
            ownership[participant] = split
    print("[OK] no participant or sample overlap")
    print("[OK] tensor shape 40 x 2 x 64 x 64")
    print("[OK] dataset verification completed successfully")


if __name__ == "__main__":
    main()
