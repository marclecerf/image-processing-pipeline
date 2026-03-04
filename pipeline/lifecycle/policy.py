"""Lifecycle policy — automatic data retention and cold-storage offload.

Two operations
--------------
**Delete** (primary operation)
    Images older than ``retention_days`` are deleted from the primary backend
    and marked ``is_deleted = 1`` in the metadata DB.  The metadata row is
    preserved permanently so that summary statistics remain accurate and the
    Analysis API can return a clear ``ImageDeletedError``.

**Offload** (optional)
    If a ``cold_backend`` is provided, images that would be deleted are instead
    copied to cold storage first, then removed from the primary backend.  The
    metadata row is updated to point at the cold backend.  The Analysis API
    transparently fetches from cold storage when needed.

Background runner
-----------------
``BackgroundLifecycleRunner`` runs the policy on a daemon thread at a
configurable interval.  It uses ``threading.Event.wait()`` (not ``time.sleep()``)
so that ``stop()`` can interrupt a sleeping runner immediately.

Integration
-----------
Start the runner after the write queue is running::

    runner = BackgroundLifecycleRunner(policy, db, interval_seconds=60)
    runner.start()
    ...
    runner.stop()

Or use it as a context manager::

    with BackgroundLifecycleRunner(policy, db) as runner:
        manager.run_all()
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from pipeline.storage.backend import StorageBackend
from pipeline.storage.metadata import MetadataDB

logger = logging.getLogger(__name__)


class LifecyclePolicy:
    """Data retention and offload policy.

    Args:
        retention_days:  Images older than this are eligible for deletion.
        primary_backend: The backend where live images are stored.
        cold_backend:    Optional cold-storage backend.  If provided, images
                         are offloaded here before being removed from primary.
    """

    def __init__(
        self,
        retention_days: float,
        primary_backend: StorageBackend,
        cold_backend: Optional[StorageBackend] = None,
    ) -> None:
        if retention_days < 0:
            raise ValueError("retention_days must be >= 0")
        self._retention_seconds = retention_days * 86400.0
        self._primary = primary_backend
        self._cold = cold_backend

    @property
    def retention_days(self) -> float:
        return self._retention_seconds / 86400.0

    def run_once(self, db: MetadataDB) -> dict:
        """Apply the lifecycle policy to all expired images.

        Returns:
            Dict with keys ``deleted``, ``offloaded``, ``errors``.
        """
        expired = db.find_expired(self._retention_seconds)
        deleted = 0
        offloaded = 0
        errors = 0

        for rec in expired:
            try:
                if self._cold is not None:
                    # Offload: copy to cold, update metadata, then delete from primary
                    data = self._primary.retrieve(rec.storage_path)
                    self._cold.store(rec.storage_path, data)
                    db.update_backend(rec.job_id, rec.iteration, rec.label, self._cold.backend_name())
                    self._primary.delete(rec.storage_path)
                    db.mark_offloaded(rec.job_id, rec.iteration, rec.label)
                    offloaded += 1
                    logger.debug(
                        "Offloaded %s/%d/%s to %s",
                        rec.job_id, rec.iteration, rec.label, self._cold.backend_name(),
                    )
                else:
                    # Pure deletion
                    self._primary.delete(rec.storage_path)
                    db.mark_deleted(rec.job_id, rec.iteration, rec.label)
                    deleted += 1
                    logger.debug(
                        "Deleted %s/%d/%s (age: %.1f days)",
                        rec.job_id,
                        rec.iteration,
                        rec.label,
                        (time.time() - rec.timestamp_ns / 1e9) / 86400,
                    )
            except Exception:
                logger.exception(
                    "Lifecycle error for %s/%d/%s", rec.job_id, rec.iteration, rec.label
                )
                errors += 1

        result = {"deleted": deleted, "offloaded": offloaded, "errors": errors}
        if expired:
            logger.info(
                "Lifecycle run: %d expired images → deleted=%d offloaded=%d errors=%d",
                len(expired), deleted, offloaded, errors,
            )
        return result


class BackgroundLifecycleRunner:
    """Runs ``LifecyclePolicy.run_once()`` periodically on a daemon thread.

    Args:
        policy:           The lifecycle policy to apply.
        db:               The metadata database.
        interval_seconds: How often to run the policy (default 300 s = 5 min).
    """

    def __init__(
        self,
        policy: LifecyclePolicy,
        db: MetadataDB,
        interval_seconds: float = 300.0,
    ) -> None:
        self._policy = policy
        self._db = db
        self._interval = interval_seconds
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background runner thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="lifecycle-runner",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "BackgroundLifecycleRunner: started (interval=%.0fs, retention=%.2fd)",
            self._interval,
            self._policy.retention_days,
        )

    def stop(self, timeout: float = 10.0) -> None:
        """Signal the runner to stop and wait for it."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._thread = None

    def run_now(self) -> dict:
        """Run the policy immediately (synchronously, from any thread)."""
        return self._policy.run_once(self._db)

    # Context manager support
    def __enter__(self) -> "BackgroundLifecycleRunner":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        # Run once immediately at startup, then on every interval
        while not self._stop_event.is_set():
            try:
                self._policy.run_once(self._db)
            except Exception:
                logger.exception("BackgroundLifecycleRunner: unhandled error")
            # Wait for the interval, but wake up immediately if stop() is called
            self._stop_event.wait(timeout=self._interval)
