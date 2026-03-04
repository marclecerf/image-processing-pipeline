"""Analysis API — query stored jobs and access image data.

Public interface::

    job = Analysis("job0")
    summary = job.summary()
    img = job[0]["absorption"]     # numpy array, iteration 0
    img = job[50]["reference"]     # numpy array, iteration 50

LRU disk cache
--------------
Fetched images are cached in ``{cache_root}`` (default: a temp directory).
Cache size is bounded by bytes (default 500 MB).  The LRU eviction policy
uses ``collections.OrderedDict`` for O(1) access/eviction.  The cache
survives process restarts: on startup it scans ``cache_root`` and populates
the in-memory index ordered by file ``mtime``.

Error handling
--------------
- ``JobNotFoundError``      — job_id not in the metadata DB.
- ``IterationNotFoundError`` — iteration has no images in the DB.
- ``LabelNotFoundError``    — label not present for that iteration.
- ``ImageDeletedError``     — image was permanently deleted (metadata preserved).
- ``ImageUnavailableError`` — backend raised (e.g. S3 not implemented).

All errors include contextual information (job_id, iteration, label).

Thread safety
-------------
The ``Analysis`` object is safe to use from multiple threads concurrently
(the LRU cache uses an RLock).  The MetadataDB uses per-thread connections.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Mapping

import numpy as np

from pipeline.storage.backend import StorageBackend
from pipeline.storage.local import LocalStorageBackend
from pipeline.storage.metadata import MetadataDB

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PipelineError(Exception):
    """Base class for all pipeline errors."""


class JobNotFoundError(PipelineError):
    def __init__(self, job_id: str) -> None:
        super().__init__(f"Job {job_id!r} not found in metadata DB")
        self.job_id = job_id


class IterationNotFoundError(PipelineError):
    def __init__(self, job_id: str, iteration: int) -> None:
        super().__init__(f"No images for job={job_id!r} iteration={iteration}")
        self.job_id = job_id
        self.iteration = iteration


class LabelNotFoundError(PipelineError):
    def __init__(self, job_id: str, iteration: int, label: str) -> None:
        super().__init__(
            f"Label {label!r} not found for job={job_id!r} iteration={iteration}"
        )
        self.job_id = job_id
        self.iteration = iteration
        self.label = label


class ImageDeletedError(PipelineError):
    """Raised when an image's data has been permanently deleted by the lifecycle policy."""

    def __init__(self, job_id: str, iteration: int, label: str, deleted_at: Optional[float]) -> None:
        msg = (
            f"Image data for job={job_id!r} iteration={iteration} label={label!r} "
            "has been permanently deleted"
        )
        if deleted_at is not None:
            import time
            age = time.time() - deleted_at
            msg += f" (deleted {age:.0f}s ago)"
        super().__init__(msg)
        self.job_id = job_id
        self.iteration = iteration
        self.label = label
        self.deleted_at = deleted_at


class ImageUnavailableError(PipelineError):
    """Raised when the image exists in metadata but cannot be fetched from its backend."""


# ---------------------------------------------------------------------------
# LRU Disk Cache
# ---------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    cache_path: Path
    size_bytes: int


class LRUDiskCache:
    """Bounded LRU cache for numpy arrays backed by disk.

    Keys are arbitrary strings (typically ``"job_id/iteration/label"``).
    Arrays are stored as ``.npy`` files in a two-level directory layout::

        {cache_root}/{key_hash[:2]}/{key_hash}.npy

    The two-level layout avoids having thousands of files in a single
    directory, which degrades ``readdir()`` performance.

    Args:
        cache_root:   Directory for cached files.
        max_size_mb:  Maximum total cache size in megabytes (default 500).
    """

    def __init__(self, cache_root: str | Path, max_size_mb: float = 500.0) -> None:
        self._root = Path(cache_root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._max_bytes = int(max_size_mb * 1024 * 1024)
        self._index: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._current_bytes = 0
        self._lock = threading.RLock()
        self._load_existing()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key: str) -> Optional[np.ndarray]:
        """Return cached array or None if not present."""
        with self._lock:
            entry = self._index.get(key)
            if entry is None:
                return None
            if not entry.cache_path.exists():
                # File was removed externally — purge from index
                self._evict_entry(key, entry)
                return None
            # Move to end (most-recently-used)
            self._index.move_to_end(key)
            return np.load(entry.cache_path)

    def put(self, key: str, data: np.ndarray) -> None:
        """Cache *data* under *key*, evicting LRU entries as needed."""
        size = data.nbytes
        if size > self._max_bytes:
            logger.debug("LRUDiskCache: array too large to cache (%d bytes > %d)", size, self._max_bytes)
            return

        cache_path = self._path_for(key)

        with self._lock:
            # If already cached, skip
            if key in self._index:
                self._index.move_to_end(key)
                return

            # Evict until there's room
            while self._current_bytes + size > self._max_bytes and self._index:
                lru_key, lru_entry = next(iter(self._index.items()))
                self._evict_entry(lru_key, lru_entry)

            # Write to disk and register
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, data)
            self._index[key] = _CacheEntry(cache_path=cache_path, size_bytes=size)
            self._current_bytes += size

    def invalidate(self, key: str) -> None:
        with self._lock:
            entry = self._index.get(key)
            if entry:
                self._evict_entry(key, entry)

    @property
    def size_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    @property
    def item_count(self) -> int:
        with self._lock:
            return len(self._index)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _path_for(self, key: str) -> Path:
        h = hashlib.sha1(key.encode()).hexdigest()
        return self._root / h[:2] / f"{h}.npy"

    def _evict_entry(self, key: str, entry: _CacheEntry) -> None:
        """Remove one entry from index and disk."""
        entry.cache_path.unlink(missing_ok=True)
        self._current_bytes -= entry.size_bytes
        self._index.pop(key, None)

    def _load_existing(self) -> None:
        """Rebuild the index from existing cache files on disk (sorted by mtime)."""
        files = sorted(self._root.glob("**/*.npy"), key=lambda p: p.stat().st_mtime)
        for path in files:
            # Derive key: not directly possible from hash; treat files as opaque
            # but track their sizes so the byte budget is respected
            size = path.stat().st_size
            if self._current_bytes + size > self._max_bytes:
                path.unlink(missing_ok=True)
                continue
            # Use the file stem as a proxy key — can't recover original key,
            # so these entries will never be "hit" but they still occupy space
            proxy_key = f"__recovered__/{path.stem}"
            self._index[proxy_key] = _CacheEntry(cache_path=path, size_bytes=size)
            self._current_bytes += size


# ---------------------------------------------------------------------------
# IterationAccessor
# ---------------------------------------------------------------------------


class IterationAccessor:
    """Returned by ``Analysis[iteration]``.  Access images by label.

    Example::

        accessor = job[0]
        img = accessor["absorption"]
    """

    def __init__(
        self,
        job_id: str,
        iteration: int,
        db: MetadataDB,
        backends: dict[str, StorageBackend],
        cache: LRUDiskCache,
    ) -> None:
        self._job_id = job_id
        self._iteration = iteration
        self._db = db
        self._backends = backends
        self._cache = cache

    def __getitem__(self, label: str) -> np.ndarray:
        return self._fetch(label)

    def _fetch(self, label: str) -> np.ndarray:
        cache_key = f"{self._job_id}/{self._iteration}/{label}"

        # 1. Check cache
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        # 2. Look up metadata
        rec = self._db.get_image(self._job_id, self._iteration, label)
        if rec is None:
            # Distinguish between "no such iteration" and "no such label"
            iterations = self._db.list_iterations(self._job_id)
            if self._iteration not in iterations:
                raise IterationNotFoundError(self._job_id, self._iteration)
            raise LabelNotFoundError(self._job_id, self._iteration, label)

        # 3. Check if deleted
        if rec.is_deleted:
            raise ImageDeletedError(self._job_id, self._iteration, label, rec.deleted_at)

        # 4. Fetch from the appropriate backend
        backend = self._backends.get(rec.backend_name)
        if backend is None:
            raise ImageUnavailableError(
                f"Backend {rec.backend_name!r} not configured for this Analysis instance"
            )

        try:
            data = backend.retrieve(rec.storage_path)
        except FileNotFoundError as exc:
            # A concurrent offload may have moved the file between the DB read
            # above (step 2) and this retrieve call (step 4 in the offload
            # sequence deletes from primary *after* step 3 updates backend_name).
            # Re-read the record once so we pick up the new backend_name and
            # retry before giving up.
            rec = self._db.get_image(self._job_id, self._iteration, label)
            if rec is None or rec.is_deleted:
                raise ImageUnavailableError(
                    f"Image file missing for job={self._job_id!r} "
                    f"iteration={self._iteration} label={label!r}: {exc}"
                ) from exc
            backend = self._backends.get(rec.backend_name)
            if backend is None:
                raise ImageUnavailableError(
                    f"Backend {rec.backend_name!r} not configured for this Analysis instance"
                )
            try:
                data = backend.retrieve(rec.storage_path)
            except (FileNotFoundError, NotImplementedError) as exc2:
                raise ImageUnavailableError(
                    f"Image file missing for job={self._job_id!r} "
                    f"iteration={self._iteration} label={label!r}: {exc2}"
                ) from exc2
        except NotImplementedError as exc:
            raise ImageUnavailableError(
                f"Backend {rec.backend_name!r} is not yet implemented: {exc}"
            ) from exc

        # 5. Cache the result
        self._cache.put(cache_key, data)
        return data

    def labels(self) -> list[str]:
        """Return the labels available for this iteration."""
        rows = self._db._conn.execute(
            "SELECT label FROM images WHERE job_id = ? AND iteration = ? AND is_deleted = 0",
            (self._job_id, self._iteration),
        ).fetchall()
        return [r[0] for r in rows]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


class Analysis:
    """Python API for querying a completed or in-progress acquisition job.

    Args:
        job_id:       The job ID to query.
        storage_root: Root directory of the local storage backend.
                      Defaults to ``./data``.
        db_path:      Path to the SQLite metadata database.
                      Defaults to ``{storage_root}/metadata.db``.
        cache_root:   Directory for the LRU disk cache.
                      Defaults to ``{storage_root}/.cache``.
        cache_size_mb: Maximum LRU cache size in megabytes (default 500).
        extra_backends: Additional backends keyed by ``backend_name``
                        (e.g. ``{"s3": S3StorageBackend(...)}``)
    """

    def __init__(
        self,
        job_id: str,
        storage_root: str | Path = "data",
        db_path: Optional[str | Path] = None,
        cache_root: Optional[str | Path] = None,
        cache_size_mb: float = 500.0,
        extra_backends: Optional[Mapping[str, StorageBackend]] = None,
    ) -> None:
        self._job_id = job_id
        storage_root = Path(storage_root)

        if db_path is None:
            db_path = storage_root / "metadata.db"
        if cache_root is None:
            cache_root = storage_root / ".cache"

        self._db = MetadataDB(db_path)
        self._cache = LRUDiskCache(cache_root, max_size_mb=cache_size_mb)

        # Backends: local is always present; extra backends may be added
        self._backends: dict[str, StorageBackend] = {
            "local": LocalStorageBackend(storage_root),
        }
        if extra_backends:
            self._backends.update(extra_backends)

        # Validate job exists
        if self._db.get_job(job_id) is None:
            raise JobNotFoundError(job_id)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def job_id(self) -> str:
        return self._job_id

    def summary(self) -> dict[str, Any]:
        """Return summary statistics for the job.

        Returns a dict with keys:
            - ``job_id``
            - ``started_at`` (Unix timestamp or None)
            - ``completed_at`` (Unix timestamp or None)
            - ``iterations_completed`` (int)
            - ``total_images`` (int)
            - ``deleted_count`` (int)
            - ``first_timestamp`` (float seconds or None)
            - ``last_timestamp`` (float seconds or None)
            - ``cameras`` (list of camera IDs)
            - ``labels`` (list of label names)
        """
        return self._db.job_summary(self._job_id)

    def __getitem__(self, iteration: int) -> IterationAccessor:
        """Return an IterationAccessor for *iteration*."""
        return IterationAccessor(
            job_id=self._job_id,
            iteration=iteration,
            db=self._db,
            backends=self._backends,
            cache=self._cache,
        )

    def __repr__(self) -> str:
        s = self._db.job_summary(self._job_id)
        return (
            f"Analysis(job_id={self._job_id!r}, "
            f"iterations={s['iterations_completed']}, "
            f"cameras={s['cameras']})"
        )
