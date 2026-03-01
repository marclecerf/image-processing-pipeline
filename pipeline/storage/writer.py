"""WriteQueue and WriterThreadPool — decoupled async image persistence.

Architecture
------------
Camera callback threads enqueue ``WriteTask`` objects and return immediately.
A fixed pool of writer threads drains the queue and performs the actual disk
I/O and database inserts.  This ensures:

- Camera timing is not affected by I/O latency spikes.
- Multiple frames can be written in parallel (bounded by ``num_workers``).
- Backpressure is managed: if the queue fills up, frames are dropped with a
  warning rather than blocking the camera thread.

Thread safety
-------------
- ``queue.Queue`` is thread-safe.
- ``LocalStorageBackend`` performs atomic writes (tmp + rename), safe under
  concurrent access.
- ``MetadataDB`` uses per-thread SQLite connections (WAL mode), safe for
  concurrent inserts from multiple writer threads.

Graceful shutdown
-----------------
``stop()`` sends one sentinel ``None`` per worker and waits for the queue to
drain before returning.  This guarantees no frames are lost on clean shutdown.
"""
from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass

import numpy as np

from pipeline.storage.backend import StorageBackend
from pipeline.storage.metadata import ImageRecord, MetadataDB

logger = logging.getLogger(__name__)

_SENTINEL = None  # signals a worker to exit


@dataclass
class WriteTask:
    """A single frame + metadata to be persisted."""

    logical_path: str  # e.g. "job0/000050/absorption.npy"
    data: np.ndarray
    record: ImageRecord


class WriteQueue:
    """Thread-safe queue that decouples camera callbacks from disk I/O.

    Args:
        backend:     The storage backend for image data.
        db:          The metadata database.
        num_workers: Number of parallel writer threads (default 4).
        maxsize:     Maximum number of pending write tasks.  When full,
                     new tasks are dropped with a warning instead of blocking.
    """

    def __init__(
        self,
        backend: StorageBackend,
        db: MetadataDB,
        num_workers: int = 4,
        maxsize: int = 500,
    ) -> None:
        self._backend = backend
        self._db = db
        self._queue: queue.Queue[WriteTask | None] = queue.Queue(maxsize=maxsize)
        self._workers: list[threading.Thread] = []
        self._num_workers = num_workers
        self._dropped = 0
        self._written = 0
        self._lock = threading.Lock()
        self._started = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the writer thread pool."""
        if self._started:
            return
        self._started = True
        for i in range(self._num_workers):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"writer-{i}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)
        logger.info("WriteQueue: started %d writer threads", self._num_workers)

    def stop(self, timeout: float = 30.0) -> None:
        """Drain the queue and stop all worker threads."""
        if not self._started:
            return
        # Signal each worker to exit
        for _ in self._workers:
            self._queue.put(_SENTINEL)
        # Wait for all workers to finish
        for t in self._workers:
            t.join(timeout=timeout)
            if t.is_alive():
                logger.warning("WriteQueue: worker %s did not stop cleanly", t.name)
        self._workers.clear()
        self._started = False
        logger.info(
            "WriteQueue: stopped. Written=%d, Dropped=%d", self._written, self._dropped
        )

    # ------------------------------------------------------------------
    # Public API (called from camera callback threads)
    # ------------------------------------------------------------------

    def submit(self, task: WriteTask) -> bool:
        """Enqueue a write task.  Returns True on success, False if dropped."""
        try:
            self._queue.put_nowait(task)
            return True
        except queue.Full:
            with self._lock:
                self._dropped += 1
            logger.warning(
                "WriteQueue full — dropping frame %s (total dropped: %d)",
                task.logical_path,
                self._dropped,
            )
            return False

    @property
    def qsize(self) -> int:
        return self._queue.qsize()

    @property
    def stats(self) -> dict:
        return {"written": self._written, "dropped": self._dropped, "queued": self.qsize}

    # ------------------------------------------------------------------
    # Worker loop (runs in writer threads)
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        """Drain the queue until a sentinel is received."""
        while True:
            task = self._queue.get()
            if task is _SENTINEL:
                break
            self._process(task)

    def _process(self, task: WriteTask) -> None:
        try:
            self._backend.store(task.logical_path, task.data)
            self._db.insert_image(task.record)
            with self._lock:
                self._written += 1
        except FileExistsError:
            # Write-once violation: log and continue (don't crash the worker)
            logger.error("Write-once violation for path %r — skipping", task.logical_path)
        except Exception:
            logger.exception("Error writing frame %r", task.logical_path)
