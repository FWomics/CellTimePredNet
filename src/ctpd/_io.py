"""Dataset loading and write-once outputs."""
import json
from pathlib import Path

import numpy as np


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def new_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refuse to overwrite nonempty output: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_dataset(path):
    path = Path(path).resolve()
    manifest = json.loads((path / "dataset.json").read_text())
    if not manifest.get("complete"):
        raise ValueError("Dataset preparation is incomplete")
    for filename in manifest["files"]:
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    return path, manifest


def finite_vector(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return values
