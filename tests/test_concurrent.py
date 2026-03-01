"""Tests for concurrent use of the Analysis API during active acquisition.

The core guarantee under test: because WriteQueue._process writes the .npy
file to disk *before* inserting the DB record, any frame visible through
Analysis.summary() is guaranteed to have its file already on disk.  Reading
threads therefore must never see ImageUnavailableError for frames that the DB
reports as present.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from pipeline.acquisition.config import CameraJobConfig, JobConfig
from pipeline.acquisition.manager import AcquisitionManager
from pipeline.analysis import Analysis, JobNotFoundError, LabelNotFoundError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NUM_FRAMES = 10  # frames per camera; at 5 fps → ~2 s of acquisition
RATE_FPS = 5.0
POLL_INTERVAL = 0.05  # seconds between reader polls


def _make_jobs(job_id: str, num_cameras: int, num_frames: int = NUM_FRAMES) -> dict[str, JobConfig]:
    return {
        job_id: JobConfig(
            job_id=job_id,
            cameras={
                f"cam{i}": CameraJobConfig(
                    camera_id=f"cam{i}",
                    exposure_ms=1.0,
                    rate_fps=RATE_FPS,
                    num_frames=num_frames,
                    label=f"chan{i}",
                )
                for i in range(num_cameras)
            },
        )
    }


def _wait_for_job(job_id: str, storage_root, db_path, timeout: float = 10.0) -> Analysis:
    """Poll until job is registered in the DB and return an Analysis for it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return Analysis(job_id, storage_root=storage_root, db_path=db_path, cache_size_mb=20)
        except JobNotFoundError:
            time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"Job {job_id!r} was not registered in DB within {timeout}s")


def _run_manager_in_background(manager: AcquisitionManager) -> tuple[threading.Thread, list]:
    errors: list[Exception] = []

    def _run():
        try:
            manager.run_all()
        except Exception as e:
            errors.append(e)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t, errors


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAnalysisConcurrentWithAcquisition:
    def test_frames_readable_during_acquisition(self, tmp_path):
        """Frames already committed to the DB are retrievable while acquisition runs.

        Verifies:
        - Analysis can be created while a job is in progress.
        - Every frame the DB reports as present can be fetched without error.
        - After acquisition completes, all expected frames are accessible.
        """
        storage_root = tmp_path / "images"
        db_path = tmp_path / "metadata.db"
        manager = AcquisitionManager(
            jobs=_make_jobs("job0", num_cameras=2),
            storage_root=storage_root,
            db_path=db_path,
            num_writers=4,
            queue_size=500,
        )

        acq_thread, acq_errors = _run_manager_in_background(manager)
        analysis = _wait_for_job("job0", storage_root, db_path)

        reader_errors: list[Exception] = []

        def reader():
            try:
                while acq_thread.is_alive():
                    summary = analysis.summary()
                    n = summary["iterations_completed"]
                    if n > 0:
                        # Access the most recently completed iteration.
                        # Both file and DB record are guaranteed present for
                        # any iteration returned by summary().
                        for label in summary["labels"]:
                            try:
                                img = analysis[n - 1][label]
                                assert isinstance(img, np.ndarray)
                                assert img.dtype == np.uint16
                            except LabelNotFoundError:
                                # A different camera's frame for this iteration
                                # may not be written yet — that is fine.
                                pass
                    time.sleep(POLL_INTERVAL)
            except Exception as e:
                reader_errors.append(e)

        reader_threads = [threading.Thread(target=reader, daemon=True) for _ in range(3)]
        for t in reader_threads:
            t.start()

        acq_thread.join(timeout=30)
        assert not acq_thread.is_alive(), "Acquisition timed out"
        for t in reader_threads:
            t.join(timeout=5)

        assert not acq_errors, f"Acquisition error: {acq_errors}"
        assert not reader_errors, f"Reader errors: {reader_errors}"

        # Post-acquisition: every frame must be accessible.
        final = analysis.summary()
        assert final["iterations_completed"] == NUM_FRAMES
        assert final["total_images"] == NUM_FRAMES * 2  # 2 cameras
        assert final["completed_at"] is not None

        for i in range(NUM_FRAMES):
            for label in ("chan0", "chan1"):
                img = analysis[i][label]
                assert isinstance(img, np.ndarray)
                assert img.shape == (480, 640)
                assert img.dtype == np.uint16

    def test_summary_count_never_decreases(self, tmp_path):
        """total_images reported by summary() must be monotonically non-decreasing.

        SQLite WAL mode lets readers see committed writes without holding any
        write lock, so the count can only stay the same or go up between polls.
        """
        storage_root = tmp_path / "images"
        db_path = tmp_path / "metadata.db"
        manager = AcquisitionManager(
            jobs=_make_jobs("job0", num_cameras=1),
            storage_root=storage_root,
            db_path=db_path,
        )

        acq_thread, acq_errors = _run_manager_in_background(manager)
        analysis = _wait_for_job("job0", storage_root, db_path)

        observed: list[int] = []
        while acq_thread.is_alive():
            observed.append(analysis.summary()["total_images"])
            time.sleep(POLL_INTERVAL)

        acq_thread.join(timeout=30)
        assert not acq_errors, f"Acquisition error: {acq_errors}"

        # Counts must never go backward.
        for i in range(1, len(observed)):
            assert observed[i] >= observed[i - 1], (
                f"Frame count decreased at sample {i}: {observed[i - 1]} → {observed[i]}"
            )

        # Final tally must match what was written.
        assert analysis.summary()["total_images"] == NUM_FRAMES

    def test_multiple_analysis_instances_concurrent(self, tmp_path):
        """Multiple Analysis objects pointing at the same job can coexist safely.

        Each reader thread creates its own Analysis instance (own DB connection,
        own LRU cache) and polls summary() while the job is being written.
        """
        storage_root = tmp_path / "images"
        db_path = tmp_path / "metadata.db"
        manager = AcquisitionManager(
            jobs=_make_jobs("job0", num_cameras=2),
            storage_root=storage_root,
            db_path=db_path,
            num_writers=4,
            queue_size=500,
        )

        acq_thread, acq_errors = _run_manager_in_background(manager)

        # Wait until the job is registered before spawning readers.
        _wait_for_job("job0", storage_root, db_path)

        reader_errors: list[Exception] = []

        def reader():
            try:
                # Each thread opens its own Analysis (its own DB connection).
                a = Analysis("job0", storage_root=storage_root, db_path=db_path, cache_size_mb=10)
                while acq_thread.is_alive():
                    s = a.summary()
                    assert s["job_id"] == "job0"
                    assert s["total_images"] >= 0
                    time.sleep(POLL_INTERVAL)
                # One final read after acquisition is done.
                s = a.summary()
                assert s["total_images"] == NUM_FRAMES * 2
            except Exception as e:
                reader_errors.append(e)

        reader_threads = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
        for t in reader_threads:
            t.start()

        acq_thread.join(timeout=30)
        assert not acq_thread.is_alive(), "Acquisition timed out"
        for t in reader_threads:
            t.join(timeout=10)

        assert not acq_errors, f"Acquisition error: {acq_errors}"
        assert not reader_errors, f"Reader errors: {reader_errors}"
