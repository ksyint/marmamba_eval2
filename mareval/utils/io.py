"""Filesystem helpers shared by the runners."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Union

import numpy as np

PathLike = Union[str, os.PathLike]


class NumpyEncoder(json.JSONEncoder):
    """Lets numpy scalars and arrays through ``json.dump`` unchanged."""

    def default(self, o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def ensure_dir(path: PathLike) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def dump_json(payload: Any, path: PathLike) -> Path:
    """Write JSON atomically so an interrupted run never leaves a truncated file."""
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, cls=NumpyEncoder, ensure_ascii=False)
    tmp.replace(path)
    return path


def load_json(path: PathLike) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def dump_csv(rows: Iterable[dict], path: PathLike) -> Path:
    import csv

    rows = list(rows)
    path = Path(path)
    ensure_dir(path.parent)
    if not rows:
        path.write_text("")
        return path
    # union of keys, in first-seen order: a metric that is absent from the
    # first row but present later (a family enabled mid-run, a NaN dropped by
    # an upstream writer) would otherwise be silently truncated out of the CSV
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    return path


def human_bytes(num: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(num) < 1024.0:
            return f"{num:.2f} {unit}"
        num /= 1024.0
    return f"{num:.2f} PiB"
