"""Tests for the Analysis API during local disk offload operations.

Offload moves image data from primary (hot) storage to a cold local directory.
The LifecyclePolicy offload sequence is:
    1. primary.retrieve(path)         — read from primary
    2. cold.store(path, data)         — write to cold
    3. db.update_backend(..., "cold_local") — redirect DB record
    4. primary.delete(path)           — remove from primary

Because step 3 precedes step 4, the Analysis API always sees a consistent
state: if the DB says "cold_local", the cold file is already present.

The tests use _ColdLocalBackend, a LocalStorageBackend subclass whose
backend_name() returns "cold_local" instead of "local". This lets Analysis
route reads for offloaded frames via extra_backends={"cold_local": cold}.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from pipeline.analysis import Analysis, ImageUnavailableError
from pipeline.lifecycle.policy import BackgroundLifecycleRunner, LifecyclePolicy
from pipeline.storage.local import LocalStorageBackend
from pipeline.storage.metadata import ImageRecord, MetadataDB

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

COLD_NAME = "cold_local"
# Retention threshold used for partial-offload tests (seconds).
# Old frames are 1000 s in the past; fresh frames are timestamped "now".
# Retention of 500 s means only old frames expire.
_RETENTION_DAYS = 500 / 86400


class _ColdLocalBackend(LocalStorageBackend):
    """LocalStorageBackend with a distinct backend_name for offload routing."""

    def backend_name(self) -> str:
        return COLD_NAME


def _seed_job(
    db: MetadataDB,
    primary: LocalStorageBackend,
    job_id: str,
    num_frames: int,
    age_seconds: float = 1000,
    width: int = 64,
    height: int = 64,
) -> dict[int, np.ndarray]:
    """Write synthetic frames to primary and register them in the DB.

    All frames get a timestamp backdated by *age_seconds* so they are
    considered expired by a LifecyclePolicy with a shorter retention window.
    Returns a mapping of iteration → original array.
    """
    db.register_job(job_id)
    originals: dict[int, np.ndarray] = {}
    for i in range(num_frames):
        data = np.full((height, width), i, dtype=np.uint16)
        logical = f"{job_id}/{i:06d}/chan0.npy"
        primary.store(logical, data)
        db.insert_image(ImageRecord(
            job_id=job_id,
            camera_id="cam0",
            label="chan0",
            iteration=i,
            timestamp_ns=int((time.time() - age_seconds) * 1e9),
            exposure_ms=1.0,
            gain=0.0,
            rate_fps=10.0,
            pixel_format="Mono16",
            width=width,
            height=height,
            storage_path=logical,
        ))
        originals[i] = data.copy()
    db.complete_job(job_id)
    return originals


def _make_analysis(
    job_id: str,
    primary_root,
    db_path,
    cold_root=None,
    cache_size_mb: float = 0,
) -> Analysis:
    """Build an Analysis for *job_id*, optionally wiring in the cold backend.

    cache_size_mb=0 disables caching so tests always exercise the backend
    path rather than returning stale cached values.
    """
    extra = {COLD_NAME: _ColdLocalBackend(cold_root)} if cold_root is not None else None
    return Analysis(
        job_id,
        storage_root=primary_root,
        db_path=db_path,
        cache_size_mb=cache_size_mb,
        extra_backends=extra,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAnalysisDuringLocalOffload:
    def test_offloaded_frames_readable_via_cold_backend(self, tmp_path):
        """After offload, frames are fetched from cold storage transparently."""
        primary_root = tmp_path / "primary"
        cold_root = tmp_path / "cold"
        db_path = tmp_path / "metadata.db"
        db = MetadataDB(db_path)
        primary = LocalStorageBackend(primary_root)
        cold = _ColdLocalBackend(cold_root)

        originals = _seed_job(db, primary, "job0", num_frames=5)

        policy = LifecyclePolicy(retention_days=0, primary_backend=primary, cold_backend=cold)
        result = policy.run_once(db)

        assert result["offloaded"] == 5
        assert result["errors"] == 0

        # Primary files removed; cold files present
        for i in range(5):
            assert not primary.exists(f"job0/{i:06d}/chan0.npy")
            assert cold.exists(f"job0/{i:06d}/chan0.npy")

        # Analysis with the cold backend reads all frames successfully
        analysis = _make_analysis("job0", primary_root, db_path, cold_root=cold_root)
        for i in range(5):
            img = analysis[i]["chan0"]
            assert isinstance(img, np.ndarray)
            np.testing.assert_array_equal(img, originals[i])

    def test_analysis_without_cold_backend_raises(self, tmp_path):
        """Analysis without extra_backends raises ImageUnavailableError for offloaded frames."""
        primary_root = tmp_path / "primary"
        cold_root = tmp_path / "cold"
        db_path = tmp_path / "metadata.db"
        db = MetadataDB(db_path)
        primary = LocalStorageBackend(primary_root)
        cold = _ColdLocalBackend(cold_root)

        _seed_job(db, primary, "job0", num_frames=3)

        policy = LifecyclePolicy(retention_days=0, primary_backend=primary, cold_backend=cold)
        policy.run_once(db)

        # "cold_local" backend not registered → Analysis cannot route the request
        analysis = _make_analysis("job0", primary_root, db_path, cold_root=None)
        with pytest.raises(ImageUnavailableError):
            analysis[0]["chan0"]

    def test_partial_offload_routes_to_correct_backend(self, tmp_path):
        """Frames on primary and frames on cold are both served correctly in one job."""
        primary_root = tmp_path / "primary"
        cold_root = tmp_path / "cold"
        db_path = tmp_path / "metadata.db"
        db = MetadataDB(db_path)
        primary = LocalStorageBackend(primary_root)
        cold = _ColdLocalBackend(cold_root)

        db.register_job("job0")
        for i in range(10):
            # Frames 0-4: backdated 1000 s → older than _RETENTION_DAYS → will be offloaded
            # Frames 5-9: timestamped now → younger than _RETENTION_DAYS → stay on primary
            age = 1000 if i < 5 else 0
            data = np.full((64, 64), i, dtype=np.uint16)
            logical = f"job0/{i:06d}/chan0.npy"
            primary.store(logical, data)
            db.insert_image(ImageRecord(
                job_id="job0", camera_id="cam0", label="chan0", iteration=i,
                timestamp_ns=int((time.time() - age) * 1e9),
                exposure_ms=1.0, gain=0.0, rate_fps=10.0, pixel_format="Mono16",
                width=64, height=64, storage_path=logical,
            ))
        db.complete_job("job0")

        policy = LifecyclePolicy(
            retention_days=_RETENTION_DAYS, primary_backend=primary, cold_backend=cold
        )
        result = policy.run_once(db)
        assert result["offloaded"] == 5
        assert result["errors"] == 0

        analysis = _make_analysis("job0", primary_root, db_path, cold_root=cold_root)
        for i in range(10):
            img = analysis[i]["chan0"]
            # Frame value encodes the iteration index — verify correct routing
            assert img[0, 0] == i, f"iteration {i}: expected {i}, got {img[0, 0]}"

        # Confirm physical locations match expectations
        for i in range(5):
            assert not primary.exists(f"job0/{i:06d}/chan0.npy"), f"frame {i} should be offloaded"
            assert cold.exists(f"job0/{i:06d}/chan0.npy"), f"frame {i} should be on cold"
        for i in range(5, 10):
            assert primary.exists(f"job0/{i:06d}/chan0.npy"), f"frame {i} should remain on primary"
            assert not cold.exists(f"job0/{i:06d}/chan0.npy"), f"frame {i} should not be on cold"

    def test_data_integrity_preserved_after_offload(self, tmp_path):
        """Pixel values read via Analysis are bit-for-bit identical before and after offload."""
        primary_root = tmp_path / "primary"
        cold_root = tmp_path / "cold"
        db_path = tmp_path / "metadata.db"
        db = MetadataDB(db_path)
        primary = LocalStorageBackend(primary_root)
        cold = _ColdLocalBackend(cold_root)

        originals = _seed_job(db, primary, "job0", num_frames=8, width=128, height=128)

        # Read from primary before offload
        analysis_pre = _make_analysis("job0", primary_root, db_path)
        before = {i: analysis_pre[i]["chan0"].copy() for i in range(8)}

        # Offload everything
        policy = LifecyclePolicy(retention_days=0, primary_backend=primary, cold_backend=cold)
        result = policy.run_once(db)
        assert result["offloaded"] == 8

        # Fresh Analysis (empty cache) reads from cold storage
        analysis_post = _make_analysis("job0", primary_root, db_path, cold_root=cold_root)
        for i in range(8):
            after = analysis_post[i]["chan0"]
            np.testing.assert_array_equal(
                before[i], after,
                err_msg=f"Data mismatch at iteration {i} after offload",
            )
            np.testing.assert_array_equal(
                originals[i], after,
                err_msg=f"Data mismatch vs original at iteration {i}",
            )

    def test_concurrent_reads_during_offload(self, tmp_path):
        """Reader threads never lose frame access while offload runs concurrently.

        The ordering guarantee (step 3 before step 4 in the offload sequence)
        ensures that if the DB says "cold_local", the cold file is already
        present. Readers therefore must never see ImageUnavailableError.
        """
        primary_root = tmp_path / "primary"
        cold_root = tmp_path / "cold"
        db_path = tmp_path / "metadata.db"
        db = MetadataDB(db_path)
        primary = LocalStorageBackend(primary_root)
        cold = _ColdLocalBackend(cold_root)

        NUM_FRAMES = 30
        originals = _seed_job(db, primary, "job0", num_frames=NUM_FRAMES)

        policy = LifecyclePolicy(retention_days=0, primary_backend=primary, cold_backend=cold)

        errors: list[Exception] = []
        offload_done = threading.Event()

        def run_offload():
            try:
                policy.run_once(db)
            except Exception as e:
                errors.append(e)
            finally:
                offload_done.set()

        def reader():
            try:
                analysis = _make_analysis("job0", primary_root, db_path, cold_root=cold_root)
                while not offload_done.is_set():
                    for i in range(NUM_FRAMES):
                        img = analysis[i]["chan0"]
                        assert isinstance(img, np.ndarray)
                        assert img.dtype == np.uint16
            except Exception as e:
                errors.append(e)

        reader_threads = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
        for t in reader_threads:
            t.start()

        offload_thread = threading.Thread(target=run_offload, daemon=True)
        offload_thread.start()
        offload_thread.join(timeout=30)
        assert not offload_thread.is_alive(), "Offload timed out"

        offload_done.set()  # wake readers that might be between iterations
        for t in reader_threads:
            t.join(timeout=10)

        assert not errors, f"Errors during concurrent offload+read: {errors}"

        # Final check: all frames accessible from cold
        analysis_final = _make_analysis("job0", primary_root, db_path, cold_root=cold_root)
        for i in range(NUM_FRAMES):
            img = analysis_final[i]["chan0"]
            assert img[0, 0] == i

    def test_background_runner_transparent_to_analysis(self, tmp_path):
        """BackgroundLifecycleRunner offloads while Analysis keeps reading without error."""
        primary_root = tmp_path / "primary"
        cold_root = tmp_path / "cold"
        db_path = tmp_path / "metadata.db"
        db = MetadataDB(db_path)
        primary = LocalStorageBackend(primary_root)
        cold = _ColdLocalBackend(cold_root)

        NUM_FRAMES = 20
        _seed_job(db, primary, "job0", num_frames=NUM_FRAMES)

        policy = LifecyclePolicy(retention_days=0, primary_backend=primary, cold_backend=cold)
        runner = BackgroundLifecycleRunner(policy, db, interval_seconds=0.01)

        analysis = _make_analysis("job0", primary_root, db_path, cold_root=cold_root)
        errors: list[Exception] = []

        runner.start()
        try:
            # Read all frames several times while the background runner is active
            for _ in range(5):
                for i in range(NUM_FRAMES):
                    try:
                        img = analysis[i]["chan0"]
                        assert isinstance(img, np.ndarray)
                    except Exception as e:
                        errors.append(e)
                time.sleep(0.02)
        finally:
            runner.stop()

        assert not errors, f"Errors during background offload: {errors}"

        # Metadata integrity: images offloaded, not deleted
        summary = analysis.summary()
        assert summary["total_images"] == NUM_FRAMES
        assert summary["deleted_count"] == 0
        assert summary["completed_at"] is not None
