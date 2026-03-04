"""LocalStorageBackend — stores images as .npy files on the local filesystem.

Atomic writes
-------------
Frames are written to ``<path>.tmp`` and then ``os.replace()``-ed to the
final path.  ``os.replace()`` is atomic on POSIX (rename(2)) and
near-atomic on Windows (NTFS).  This prevents the Analysis API from ever
loading a partial array.

Directory layout
----------------
Physical path = ``{storage_root}/{logical_path}``

Example::

    storage_root = "/data/pipeline"
    logical_path = "job0/000050/absorption.npy"
    physical_path = "/data/pipeline/job0/000050/absorption.npy"
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np

from pipeline.storage.backend import StorageBackend


class LocalStorageBackend(StorageBackend):
    """Filesystem backend using NumPy .npy files."""

    def __init__(self, storage_root: str | Path, name="local") -> None:
        self._root = Path(storage_root)
        self._root.mkdir(parents=True, exist_ok=True)
        self.name = name

    # ------------------------------------------------------------------
    # StorageBackend implementation
    # ------------------------------------------------------------------

    def store(self, logical_path: str, data: np.ndarray) -> None:
        physical = self._physical(logical_path)
        if physical.exists():
            raise FileExistsError(f"Write-once violation: {logical_path!r} already exists")
        physical.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write via tmp file + rename.
        # Pass a file object to np.save — when given a string/Path, np.save
        # appends ".npy" automatically, which would break the rename.
        tmp = physical.parent / f".{physical.stem}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp, "wb") as f:
                np.save(f, data)
            os.replace(tmp, physical)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def retrieve(self, logical_path: str) -> np.ndarray:
        physical = self._physical(logical_path)
        if not physical.exists():
            raise FileNotFoundError(f"Image not found at {logical_path!r}")
        return np.load(physical)

    def delete(self, logical_path: str) -> None:
        physical = self._physical(logical_path)
        physical.unlink(missing_ok=True)

    def exists(self, logical_path: str) -> bool:
        return self._physical(logical_path).exists()

    def backend_name(self) -> str:
        return self.name

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def storage_root(self) -> Path:
        return self._root

    def _physical(self, logical_path: str) -> Path:
        # Guard against path traversal
        resolved = (self._root / logical_path).resolve()
        if not str(resolved).startswith(str(self._root.resolve())):
            raise ValueError(f"Path traversal detected: {logical_path!r}")
        return resolved
