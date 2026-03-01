"""Tests for the lifecycle policy."""
from __future__ import annotations

import time

import numpy as np
import pytest

from pipeline.lifecycle.policy import BackgroundLifecycleRunner, LifecyclePolicy
from pipeline.storage.metadata import ImageRecord, MetadataDB


def _insert_old_image(db, backend, job_id, iteration, label, age_seconds):
    """Insert an image record whose timestamp is in the past."""
    data = np.zeros((64, 64), dtype=np.uint16)
    logical = f"{job_id}/{iteration:06d}/{label}.npy"
    backend.store(logical, data)
    rec = ImageRecord(
        job_id=job_id,
        camera_id="cam0",
        label=label,
        iteration=iteration,
        timestamp_ns=int((time.time() - age_seconds) * 1e9),
        exposure_ms=1.0,
        gain=0.0,
        rate_fps=10.0,
        pixel_format="Mono16",
        width=64,
        height=64,
        storage_path=logical,
    )
    db.insert_image(rec)


class TestLifecyclePolicy:
    def test_deletes_expired_images(self, db, backend):
        db.register_job("job0")
        _insert_old_image(db, backend, "job0", 0, "absorption", age_seconds=200)
        _insert_old_image(db, backend, "job0", 1, "absorption", age_seconds=200)

        policy = LifecyclePolicy(retention_days=0, primary_backend=backend)
        result = policy.run_once(db)

        assert result["deleted"] == 2
        assert result["errors"] == 0

        # Metadata preserved
        rec = db.get_image("job0", 0, "absorption")
        assert rec is not None
        assert rec.is_deleted
        assert rec.deleted_at is not None

        # Data deleted
        assert not backend.exists("job0/000000/absorption.npy")

    def test_fresh_images_not_deleted(self, db, backend):
        db.register_job("job0")
        _insert_old_image(db, backend, "job0", 0, "absorption", age_seconds=1)

        policy = LifecyclePolicy(retention_days=1.0, primary_backend=backend)
        result = policy.run_once(db)

        assert result["deleted"] == 0
        assert backend.exists("job0/000000/absorption.npy")

    def test_summary_preserved_after_deletion(self, db, backend):
        db.register_job("job0")
        for i in range(5):
            _insert_old_image(db, backend, "job0", i, "absorption", age_seconds=200)

        policy = LifecyclePolicy(retention_days=0, primary_backend=backend)
        policy.run_once(db)

        summary = db.job_summary("job0")
        assert summary["total_images"] == 5
        assert summary["deleted_count"] == 5

    def test_offload_to_cold_backend(self, db, backend, tmp_path):
        from pipeline.storage.local import LocalStorageBackend

        cold = LocalStorageBackend(tmp_path / "cold")
        db.register_job("job0")
        _insert_old_image(db, backend, "job0", 0, "absorption", age_seconds=200)

        policy = LifecyclePolicy(retention_days=0, primary_backend=backend, cold_backend=cold)
        result = policy.run_once(db)

        assert result["offloaded"] == 1
        assert result["deleted"] == 0

        # Removed from primary
        assert not backend.exists("job0/000000/absorption.npy")
        # Available in cold
        assert cold.exists("job0/000000/absorption.npy")

        # Metadata points to cold backend
        rec = db.get_image("job0", 0, "absorption")
        assert rec.backend_name == "local"  # cold is also a LocalStorageBackend
        assert not rec.is_deleted


class TestBackgroundLifecycleRunner:
    def test_runs_in_background(self, db, backend):
        db.register_job("job0")
        _insert_old_image(db, backend, "job0", 0, "absorption", age_seconds=200)

        policy = LifecyclePolicy(retention_days=0, primary_backend=backend)
        runner = BackgroundLifecycleRunner(policy, db, interval_seconds=0.05)

        with runner:
            time.sleep(0.2)  # allow at least one run

        assert not backend.exists("job0/000000/absorption.npy")

    def test_run_now(self, db, backend):
        db.register_job("job0")
        _insert_old_image(db, backend, "job0", 0, "absorption", age_seconds=200)

        policy = LifecyclePolicy(retention_days=0, primary_backend=backend)
        runner = BackgroundLifecycleRunner(policy, db, interval_seconds=3600)
        result = runner.run_now()

        assert result["deleted"] == 1

    def test_stop_is_clean(self, db, backend):
        policy = LifecyclePolicy(retention_days=1, primary_backend=backend)
        runner = BackgroundLifecycleRunner(policy, db, interval_seconds=0.01)
        runner.start()
        time.sleep(0.05)
        runner.stop(timeout=2.0)
        assert runner._thread is None
