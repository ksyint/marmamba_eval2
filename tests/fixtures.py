"""Synthetic datasets that mimic the real layouts.

The real SynDeepLesion and CLINIC-metal releases are gated and tens of
gigabytes, so every test here builds a miniature version with the same
directory structure, file names and HDF5/NIfTI keys.  That makes the loaders,
the manifest parsing, the mask grouping and the metric pipeline testable on
any machine, with no download and no GPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np


def make_syn_deeplesion(root: Path, num_cases: int = 3, size: int = 64,
                        seed: int = 0) -> Path:
    """Build a miniature SynDeepLesion tree and return its root."""
    import h5py

    rng = np.random.default_rng(seed)
    root = Path(root)
    image_root = root / "test_640geo"
    image_root.mkdir(parents=True, exist_ok=True)

    case_ids: List[str] = []
    for case in range(num_cases):
        case_id = f"{case:06d}_01_01"
        case_ids.append(case_id)
        case_dir = image_root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        clean = rng.random((size, size)).astype(np.float32)
        with h5py.File(case_dir / "gt.h5", "w") as handle:
            handle.create_dataset("image", data=clean)

        for index in range(10):
            corrupted = np.clip(clean + 0.05 * rng.standard_normal(clean.shape), 0, 1)
            with h5py.File(case_dir / f"{index}.h5", "w") as handle:
                handle.create_dataset("ma_CT", data=corrupted.astype(np.float32))

    (root / "test_640geo_dir.txt").write_text(
        "\n".join(f"{case_id}/gt.h5" for case_id in case_ids) + "\n"
    )

    masks = np.zeros((512, 512, 10), dtype=np.float32)
    yy, xx = np.mgrid[0:512, 0:512]
    centre = 256
    for index in range(10):
        radius = 40 + index * 12
        masks[..., index] = (
            (yy - centre) ** 2 + (xx - centre) ** 2 <= radius ** 2
        ).astype(np.float32)
    np.save(root / "testmask.npy", masks)
    return root


def make_clinic_metal(root: Path, num_volumes: int = 2, slices: int = 3,
                      size: int = 64, seed: int = 0) -> Path:
    """Build a miniature CLINIC-metal tree of NIfTI volumes in HU."""
    import nibabel

    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    for volume in range(num_volumes):
        data = rng.uniform(-200.0, 400.0, size=(size, size, slices)).astype(np.float32)
        data[size // 3: size // 3 + 4, size // 3: size // 3 + 4, :] = 3000.0
        nibabel.save(nibabel.Nifti1Image(data, np.eye(4)), str(root / f"case_{volume}.nii.gz"))
    return root
