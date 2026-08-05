"""Dataset integrity checks, run before an evaluation rather than during one.

A half-finished download of SynDeepLesion looks fine to ``ls`` and fails an
hour into a 2,000-case run.  These functions walk the manifest, confirm every
file the loader will ask for, and — with ``deep=True`` — open each HDF5 and
check the dataset key, which is what catches a file that transferred as an
empty or truncated container.

Both return a report dict rather than raising, so a caller can print every
problem at once instead of one per re-run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from mareval.data.syn_deeplesion import (
    IMAGE_DIR,
    MANIFEST,
    MASK_FILE,
    NUM_MASKS,
    SynDeepLesionDataset,
)

__all__ = ["verify_syn_deeplesion", "verify_clinic_metal"]

MAX_EXAMPLES = 10


def verify_syn_deeplesion(root, deep: bool = False) -> Dict[str, object]:
    """Check the SynDeepLesion tree.

    ``deep`` additionally opens every HDF5 file and confirms its dataset key.
    That is roughly ``num_cases * 11`` file opens, so it is off by default and
    worth turning on once, after a download.
    """
    root = Path(root)
    report: Dict[str, object] = {
        "dataset": "syn_deeplesion",
        "root": str(root),
        "deep": bool(deep),
        "ok": False,
        "problems": [],
        "missing_files": [],
        "missing_examples": [],
        "bad_keys": [],
        "num_missing_files": 0,
        "num_bad_keys": 0,
        "num_cases": 0,
        "expected_images": 0,
    }
    problems: List[str] = list(report["problems"])

    manifest_path = root / MANIFEST
    image_root = root / IMAGE_DIR
    mask_path = root / MASK_FILE

    for path, label in ((manifest_path, MANIFEST), (image_root, IMAGE_DIR),
                        (mask_path, MASK_FILE)):
        if not path.exists():
            problems.append(f"missing {label} at {path}")
    if problems:
        report["problems"] = problems
        return report

    try:
        case_ids = SynDeepLesionDataset._read_manifest(manifest_path)
    except ValueError as error:
        report["problems"] = problems + [str(error)]
        return report

    report["num_cases"] = len(case_ids)
    report["expected_images"] = len(case_ids) * NUM_MASKS

    try:
        masks = np.load(mask_path)
        if masks.ndim != 3 or masks.shape[-1] != NUM_MASKS:
            problems.append(
                f"{MASK_FILE} has shape {masks.shape}, expected (H, W, {NUM_MASKS})"
            )
        report["mask_shape"] = list(masks.shape)
    except Exception as error:  # noqa: BLE001
        problems.append(f"could not read {MASK_FILE}: {error}")

    missing: List[str] = []
    bad_keys: List[str] = []

    for case_id in case_ids:
        case_dir = image_root / case_id
        expected = [("gt.h5", "image")] + [(f"{i}.h5", "ma_CT") for i in range(NUM_MASKS)]
        for name, key in expected:
            path = case_dir / name
            if not path.is_file():
                missing.append(str(path))
                continue
            if deep and not _has_key(path, key):
                bad_keys.append(f"{path} (expected key {key!r})")

    report["missing_files"] = missing
    report["missing_examples"] = missing[:MAX_EXAMPLES]
    report["num_missing_files"] = len(missing)
    report["bad_keys"] = bad_keys[:MAX_EXAMPLES]
    report["num_bad_keys"] = len(bad_keys)

    if missing:
        problems.append(f"{len(missing)} expected file(s) are absent")
    if bad_keys:
        problems.append(f"{len(bad_keys)} file(s) have the wrong HDF5 key")

    report["problems"] = problems
    report["ok"] = not problems
    return report


def _has_key(path: Path, key: str) -> bool:
    try:
        import h5py

        with h5py.File(path, "r") as handle:
            return key in handle
    except Exception:  # noqa: BLE001 - unreadable counts as bad
        return False


def verify_clinic_metal(root) -> Dict[str, object]:
    """Check that CLINIC-metal exists and holds readable NIfTI volumes."""
    root = Path(root)
    report: Dict[str, object] = {
        "dataset": "clinic_metal",
        "root": str(root),
        "ok": False,
        "problems": [],
        "num_volumes": 0,
        "volumes": [],
    }
    problems: List[str] = []

    if not root.is_dir():
        report["problems"] = [f"{root} does not exist"]
        return report

    volumes = sorted(
        path for path in root.iterdir()
        if path.is_file() and str(path.name).endswith((".nii", ".nii.gz"))
    )
    if not volumes:
        report["problems"] = [f"no NIfTI volumes (.nii/.nii.gz) under {root}"]
        return report

    report["num_volumes"] = len(volumes)
    report["volumes"] = [path.name for path in volumes[:MAX_EXAMPLES]]

    unreadable = []
    for path in volumes:
        try:
            import nibabel

            shape = nibabel.load(str(path)).shape
            if len(shape) < 3:
                unreadable.append(f"{path.name} is {len(shape)}-D, expected 3-D")
        except Exception as error:  # noqa: BLE001
            unreadable.append(f"{path.name}: {error}")

    if unreadable:
        problems.append(f"{len(unreadable)} volume(s) unreadable: {unreadable[:3]}")

    report["problems"] = problems
    report["ok"] = not problems
    return report
