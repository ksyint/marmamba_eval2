"""SynDeepLesion: the quantitative benchmark, 200 clean slices x 10 metal masks.

Reconstructed for this fork.  The module was absent from the ``eval2`` branch —
``.gitignore`` carried a bare ``data/`` pattern, which git matches at any depth,
so ``mareval/data/`` was never committed and every script that imports
``mareval.data.syn_deeplesion`` failed on a fresh clone.  The pattern is now
anchored to ``/data/`` and the package is tracked; the behaviour below is the
one the existing test suite in ``tests/unit/test_data.py`` pins.

Layout, as released::

    <root>/
      test_640geo_dir.txt          one line per case: "000123_04_01/gt.h5"
      test_640geo/<case>/gt.h5     clean CT,   HDF5 key "image"
      test_640geo/<case>/<i>.h5    metal case, HDF5 key "ma_CT",  i in 0..9
      testmask.npy                 (512, 512, 10) float metal masks
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

__all__ = [
    "METAL_GROUPS",
    "GROUP_OF_INDEX",
    "SynDeepLesionSample",
    "SynDeepLesionDataset",
]

#: Metal-size grouping by mask index, following the paper's table.
METAL_GROUPS: Dict[str, List[int]] = {
    "Large": [1, 7, 6],
    "Medium": [2, 0],
    "Small": [9, 8, 4],
    "Tiny": [3, 5],
}

GROUP_OF_INDEX: Dict[int, str] = {
    index: group for group, indices in METAL_GROUPS.items() for index in indices
}

MANIFEST = "test_640geo_dir.txt"
IMAGE_DIR = "test_640geo"
MASK_FILE = "testmask.npy"
NUM_MASKS = 10


@dataclass
class SynDeepLesionSample:
    """One (clean slice, metal mask) pair."""

    sample_id: str
    case_id: str
    mask_index: int
    group: str
    input: np.ndarray
    gt: np.ndarray
    mask: np.ndarray


def _read_h5(path: Path, key: str) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as handle:
        if key not in handle:
            raise KeyError(
                f"{path} has no dataset {key!r} (found: {sorted(handle.keys())})"
            )
        return np.asarray(handle[key][()], dtype=np.float32)


def _resize(array: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resize, matching the upstream mask handling.

    Bilinear, not nearest: it is what produced the published numbers, and it
    is why a resized mask has a fractional rim.  The scoring protocol excludes
    ``mask == 1`` only, so that rim is scored like tissue — deliberate, and
    pinned by a test.
    """
    import cv2

    if array.shape[0] == size and array.shape[1] == size:
        return array.astype(np.float32)
    return cv2.resize(array.astype(np.float32), (size, size),
                      interpolation=cv2.INTER_LINEAR)


class SynDeepLesionDataset:
    """Every case paired with every requested metal mask.

    ``limit`` truncates *cases*, not images, so ``limit=2`` still yields both
    a Large and a Tiny mask for each of the two cases and a smoke run stays
    representative of the group structure.
    """

    def __init__(
        self,
        root,
        limit: Optional[int] = None,
        mask_indices: Optional[Sequence[int]] = None,
        groups: Optional[Sequence[str]] = None,
        size: int = 416,
    ) -> None:
        self.root = Path(root)
        self.size = int(size)

        manifest_path = self.root / MANIFEST
        image_root = self.root / IMAGE_DIR
        mask_path = self.root / MASK_FILE

        missing = [
            str(path) for path in (manifest_path, image_root, mask_path)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "SynDeepLesion layout incomplete under "
                f"{self.root}: missing {', '.join(missing)}. Expected "
                f"{MANIFEST}, {IMAGE_DIR}/ and {MASK_FILE} — see docs/datasets.md."
            )

        self.case_ids = self._read_manifest(manifest_path)
        if limit is not None:
            self.case_ids = self.case_ids[: int(limit)]

        self.mask_indices = self._select_masks(mask_indices, groups)
        self._masks = np.load(mask_path)
        if self._masks.ndim != 3 or self._masks.shape[-1] != NUM_MASKS:
            raise ValueError(
                f"{mask_path} should have shape (H, W, {NUM_MASKS}); "
                f"got {self._masks.shape}"
            )
        self._mask_cache: Dict[int, np.ndarray] = {}

    # -- construction helpers ---------------------------------------------

    @staticmethod
    def _read_manifest(path: Path) -> List[str]:
        case_ids: List[str] = []
        for line_number, raw in enumerate(path.read_text().splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            if "/" not in line:
                raise ValueError(
                    f"{path}:{line_number}: {line!r} has no directory component. "
                    'Each line should look like "000123_04_01/gt.h5".'
                )
            case_ids.append(line.split("/")[0])
        if not case_ids:
            raise ValueError(f"{path} lists no cases")
        return case_ids

    @staticmethod
    def _select_masks(
        mask_indices: Optional[Sequence[int]], groups: Optional[Sequence[str]]
    ) -> List[int]:
        if groups:
            unknown = [g for g in groups if g not in METAL_GROUPS]
            if unknown:
                raise ValueError(
                    f"unknown metal group(s) {unknown}; "
                    f"choose from {sorted(METAL_GROUPS)}"
                )
            selected = {i for group in groups for i in METAL_GROUPS[group]}
        elif mask_indices:
            selected = set()
            for index in mask_indices:
                value = int(index)
                if not 0 <= value < NUM_MASKS:
                    raise ValueError(
                        f"mask index {value} is outside [0, {NUM_MASKS - 1}]"
                    )
                selected.add(value)
        else:
            selected = set(range(NUM_MASKS))
        return sorted(selected)

    # -- access -----------------------------------------------------------

    def mask_for(self, index: int) -> np.ndarray:
        """The metal mask at ``index``, resized to the evaluation resolution."""
        if index not in self._mask_cache:
            self._mask_cache[index] = _resize(self._masks[..., index], self.size)
        return self._mask_cache[index]

    def __len__(self) -> int:
        return len(self.case_ids) * len(self.mask_indices)

    def __getitem__(self, item: int) -> SynDeepLesionSample:
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)

        case_position, mask_position = divmod(item, len(self.mask_indices))
        case_id = self.case_ids[case_position]
        mask_index = self.mask_indices[mask_position]

        case_dir = self.root / IMAGE_DIR / case_id
        gt = _read_h5(case_dir / "gt.h5", "image")
        corrupted = _read_h5(case_dir / f"{mask_index}.h5", "ma_CT")
        mask = self.mask_for(mask_index)

        if gt.shape[-2:] != mask.shape:
            raise ValueError(
                f"data.size={self.size} produces a {mask.shape} mask but "
                f"{case_dir/'gt.h5'} holds a {gt.shape} image. Set data.size to "
                "the resolution the images are stored at (416 for the released "
                "SynDeepLesion test split)."
            )

        return SynDeepLesionSample(
            sample_id=f"{case_id}_{mask_index}",
            case_id=case_id,
            mask_index=mask_index,
            group=GROUP_OF_INDEX[mask_index],
            input=corrupted,
            gt=gt,
            mask=mask,
        )

    def __iter__(self) -> Iterator[SynDeepLesionSample]:
        for item in range(len(self)):
            yield self[item]

    def summary(self) -> Dict[str, object]:
        return {
            "name": "syn_deeplesion",
            "root": str(self.root),
            "num_cases": len(self.case_ids),
            "num_masks": len(self.mask_indices),
            "num_images": len(self),
            "mask_indices": list(self.mask_indices),
            "groups": sorted({GROUP_OF_INDEX[i] for i in self.mask_indices}),
            "size": self.size,
        }
