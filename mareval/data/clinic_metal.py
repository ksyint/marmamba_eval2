"""CLINIC-metal: real clinical scans, no ground truth, qualitative only.

Reconstructed for this fork alongside :mod:`mareval.data.syn_deeplesion`; see
that module's note on why the package was missing.

Volumes are NIfTI in Hounsfield units.  Everything downstream works in linear
attenuation, so slices are converted on load with the water constant the
upstream code used, and the metal is found by thresholding rather than from a
released mask — there is none, because these are real patients.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

__all__ = [
    "MU_WATER",
    "METAL_THRESHOLD_HU",
    "hu_to_mu",
    "metal_threshold_mu",
    "ClinicMetalSample",
    "ClinicMetalDataset",
]

#: Linear attenuation of water at the effective energy, the upstream constant.
MU_WATER = 0.192

#: Everything above this is treated as implant.  2500 HU is well clear of
#: cortical bone (~1900 HU at its densest) and comfortably below the values
#: steel and titanium reach.
METAL_THRESHOLD_HU = 2500.0

NIFTI_SUFFIXES = (".nii", ".nii.gz")


def hu_to_mu(hu):
    """Hounsfield units to linear attenuation: ``mu = HU/1000 * mu_water + mu_water``."""
    return np.asarray(hu, dtype=np.float32) / 1000.0 * MU_WATER + MU_WATER


def metal_threshold_mu(threshold_hu: float = METAL_THRESHOLD_HU) -> float:
    """The metal threshold expressed in attenuation."""
    return float(threshold_hu) / 1000.0 * MU_WATER + MU_WATER


@dataclass
class ClinicMetalSample:
    """One axial slice, with the implant located and blanked."""

    sample_id: str
    volume_id: str
    slice_index: int
    input: np.ndarray
    mask: np.ndarray
    masked_input: np.ndarray


def _resize(array: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    import cv2

    if array.shape[0] == size and array.shape[1] == size:
        return array.astype(np.float32)
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(array.astype(np.float32), (size, size), interpolation=interpolation)


class ClinicMetalDataset:
    """Every axial slice of every volume under ``root``.

    ``root`` must already exist.  Upstream called ``makedirs`` on this path,
    so a typo produced an empty directory and a run that scored nothing while
    reporting success; here a wrong path raises and creates nothing.
    """

    def __init__(
        self,
        root,
        size: int = 416,
        limit_volumes: Optional[int] = None,
        limit_slices: Optional[int] = None,
        threshold_hu: float = METAL_THRESHOLD_HU,
    ) -> None:
        self.root = Path(root)
        self.size = int(size)
        self.threshold_hu = float(threshold_hu)
        self.threshold_mu = metal_threshold_mu(threshold_hu)

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"CLINIC-metal root {self.root} does not exist. It is not created "
                "for you — check the path rather than running on an empty tree."
            )

        self.volume_paths: List[Path] = sorted(
            path for path in self.root.iterdir()
            if path.is_file() and str(path.name).endswith(NIFTI_SUFFIXES)
        )
        if not self.volume_paths:
            raise FileNotFoundError(f"no NIfTI volumes (.nii/.nii.gz) under {self.root}")

        if limit_volumes is not None:
            self.volume_paths = self.volume_paths[: int(limit_volumes)]

        self._index: List[tuple] = []
        self._cache: Dict[str, np.ndarray] = {}
        for path in self.volume_paths:
            depth = self._volume(path).shape[-1]
            if limit_slices is not None:
                depth = min(depth, int(limit_slices))
            self._index.extend((path, position) for position in range(depth))

    def _volume(self, path: Path) -> np.ndarray:
        key = str(path)
        if key not in self._cache:
            import nibabel

            self._cache[key] = np.asarray(
                nibabel.load(str(path)).get_fdata(), dtype=np.float32
            )
        return self._cache[key]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, item: int) -> ClinicMetalSample:
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)

        path, slice_index = self._index[item]
        volume_id = str(path.name).split(".")[0]

        slice_hu = self._volume(path)[..., slice_index]
        attenuation = _resize(hu_to_mu(slice_hu), self.size)
        mask = (attenuation >= self.threshold_mu).astype(np.float32)

        return ClinicMetalSample(
            sample_id=f"{volume_id}_{slice_index:04d}",
            volume_id=volume_id,
            slice_index=int(slice_index),
            input=attenuation,
            mask=mask,
            masked_input=attenuation * (1.0 - mask),
        )

    def __iter__(self) -> Iterator[ClinicMetalSample]:
        for item in range(len(self)):
            yield self[item]

    def summary(self) -> Dict[str, object]:
        return {
            "name": "clinic_metal",
            "root": str(self.root),
            "num_volumes": len(self.volume_paths),
            "num_slices": len(self),
            "size": self.size,
            "threshold_hu": self.threshold_hu,
            "has_ground_truth": False,
        }
