"""AcquisitionManager — orchestrates multiple concurrent jobs.

Camera claiming
---------------
Multiple jobs may share the same physical cameras (e.g. cam1 appears in both
job0 and job1).  A job can only run when ALL of its cameras are free.

The manager uses a ``threading.Condition`` for camera availability.  Each job
worker thread waits until it can atomically claim the full set of cameras it
needs (all-or-nothing).  This avoids partial claims and the deadlock they
cause (job A holds cam0 waiting for cam1; job B holds cam1 waiting for cam0).

Concurrency
-----------
Each job runs in its own thread from a ``ThreadPoolExecutor``.  The main
thread (``run_all()``) submits all jobs and waits for them to complete.

Usage::

    manager = AcquisitionManager.from_yaml("jobs/example.yaml", storage_root="data")
    manager.run_all()          # blocks until all jobs finish
    manager.write_queue.stats  # throughput stats
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import yaml

from pipeline.acquisition.config import JobConfig, load_jobs_yaml
from pipeline.acquisition.job import JobRunner
from pipeline.camera.fake import FakeCamera
from pipeline.storage.local import LocalStorageBackend
from pipeline.storage.metadata import MetadataDB
from pipeline.storage.writer import WriteQueue

logger = logging.getLogger(__name__)


class AcquisitionManager:
    """Manages camera resources and concurrent job execution.

    Args:
        jobs:         Dict of job_id → JobConfig.
        storage_root: Directory where image data is written.
        db_path:      Path to the SQLite metadata database.
        num_writers:  Number of writer threads in the write queue.
        queue_size:   Max pending write tasks before frames are dropped.
    """

    def __init__(
        self,
        jobs: dict[str, JobConfig],
        storage_root: str | Path,
        db_path: str | Path,
        num_writers: int = 4,
        queue_size: int = 500,
    ) -> None:
        self._jobs = jobs
        self._storage_root = Path(storage_root)
        self._db_path = Path(db_path)

        # Discover all camera IDs mentioned across all jobs
        all_cam_ids = {cam_id for job in jobs.values() for cam_id in job.camera_ids}

        # Create one FakeCamera per unique camera ID
        self._cameras: dict[str, FakeCamera] = {
            cam_id: FakeCamera(cam_id) for cam_id in all_cam_ids
        }
        logger.info("AcquisitionManager: %d cameras, %d jobs", len(self._cameras), len(jobs))

        # Camera availability tracking
        self._in_use: set[str] = set()
        self._cam_condition = threading.Condition(threading.Lock())

        # Shared storage infrastructure
        self._backend = LocalStorageBackend(storage_root)
        self._db = MetadataDB(db_path)
        self._write_queue = WriteQueue(
            backend=self._backend,
            db=self._db,
            num_workers=num_writers,
            maxsize=queue_size,
        )

    # ------------------------------------------------------------------
    # Convenience constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        storage_root: str | Path,
        db_path: Optional[str | Path] = None,
        **kwargs,
    ) -> "AcquisitionManager":
        """Create an AcquisitionManager from a YAML job file."""
        jobs = load_jobs_yaml(yaml_path)
        if db_path is None:
            db_path = Path(storage_root) / "metadata.db"
        return cls(jobs=jobs, storage_root=storage_root, db_path=db_path, **kwargs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def write_queue(self) -> WriteQueue:
        return self._write_queue

    @property
    def db(self) -> MetadataDB:
        return self._db

    @property
    def backend(self) -> LocalStorageBackend:
        return self._backend

    def run_all(self) -> None:
        """Execute all jobs concurrently.  Blocks until all complete."""
        self._write_queue.start()
        futures = {}
        try:
            with ThreadPoolExecutor(
                max_workers=len(self._jobs), thread_name_prefix="job-worker"
            ) as pool:
                for job_id, job_config in self._jobs.items():
                    future = pool.submit(self._run_job, job_id, job_config)
                    futures[future] = job_id

                for future in as_completed(futures):
                    job_id = futures[future]
                    try:
                        future.result()
                        logger.info("Job %r: finished successfully", job_id)
                    except Exception:
                        logger.exception("Job %r: failed", job_id)
        finally:
            self._write_queue.stop()

    # ------------------------------------------------------------------
    # Internal job execution
    # ------------------------------------------------------------------

    def _run_job(self, job_id: str, job_config: JobConfig) -> None:
        """Wait for cameras, run the job, then release cameras."""
        cam_ids = set(job_config.camera_ids)
        self._claim_cameras(cam_ids, job_id)
        try:
            cameras = {cam_id: self._cameras[cam_id] for cam_id in cam_ids}
            runner = JobRunner(
                job_config=job_config,
                write_queue=self._write_queue,
                db=self._db,
                cameras=cameras,
            )
            runner.run()
        finally:
            self._release_cameras(cam_ids, job_id)

    def _claim_cameras(self, cam_ids: set[str], job_id: str) -> None:
        """Block until all cameras in *cam_ids* are available, then claim them atomically."""
        with self._cam_condition:
            while cam_ids & self._in_use:
                waiting_for = cam_ids & self._in_use
                logger.debug(
                    "Job %r: waiting for cameras %s", job_id, waiting_for
                )
                self._cam_condition.wait()
            # All cameras are free — claim them atomically
            self._in_use |= cam_ids
            logger.debug("Job %r: claimed cameras %s", job_id, cam_ids)

    def _release_cameras(self, cam_ids: set[str], job_id: str) -> None:
        with self._cam_condition:
            self._in_use -= cam_ids
            self._cam_condition.notify_all()
            logger.debug("Job %r: released cameras %s", job_id, cam_ids)
