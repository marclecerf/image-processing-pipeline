"""StorageBackend — abstract interface for image data backends.

All backends work with *logical paths* (e.g. ``"job0/000050/absorption.npy"``)
so that the rest of the system is decoupled from the physical storage layout.
Implementations translate logical paths to their own namespacing scheme
(local filesystem paths, S3 object keys, etc.).

Write atomicity contract
------------------------
Implementations MUST write atomically: write to a temporary location, then
rename/complete to the final path.  This ensures readers never observe partial
arrays, which is important because the Analysis API can query the store while
acquisition is in progress.

Write-once contract
-------------------
Calling ``store()`` for a path that already exists should raise
``FileExistsError``.  The uniqueness constraint in SQLite (UNIQUE on
job_id, iteration, label) enforces this at the metadata level; backends
enforce it at the data level.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class StorageBackend(ABC):
    """Abstract base class for image data storage backends."""

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    @abstractmethod
    def store(self, logical_path: str, data: np.ndarray) -> None:
        """Write *data* to *logical_path*.

        Raises:
            FileExistsError: if the path already exists (write-once).
        """

    @abstractmethod
    def retrieve(self, logical_path: str) -> np.ndarray:
        """Read and return the array at *logical_path*.

        Raises:
            FileNotFoundError: if the path does not exist.
        """

    @abstractmethod
    def delete(self, logical_path: str) -> None:
        """Delete the object at *logical_path*.

        Idempotent: does not raise if the path is already absent.
        """

    @abstractmethod
    def exists(self, logical_path: str) -> bool:
        """Return True if *logical_path* is present in this backend."""

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @abstractmethod
    def backend_name(self) -> str:
        """Short identifier used in the metadata DB (e.g. ``"local"``, ``"s3"``)."""
