"""Tests for the storage layer."""
from __future__ import annotations

import time
import threading

import numpy as np
import pytest

from pipeline.storage.local import LocalStorageBackend
from pipeline.storage.metadata import MetadataDB, ImageRecord
from pipeline.storage.writer import WriteQueue, WriteTask


class TestLocalStorageBackend:
    def test_store_and_retrieve(self, backend):
        data = np.arange(100, dtype=np.uint16).reshape(10, 10)
        backend.store("job0/000000/absorption.npy", data)
        loaded = backend.retrieve("job0/000000/absorption.npy")
        np.testing.assert_array_equal(data, loaded)

    def test_write_once_raises(self, backend):
        data = np.zeros((5, 5), dtype=np.uint16)
        backend.store("job0/000000/label.npy", data)
        with pytest.raises(FileExistsError):
            backend.store("job0/000000/label.npy", data)

    def test_retrieve_missing_raises(self, backend):
        with pytest.raises(FileNotFoundError):
            backend.retrieve("nonexistent/000000/label.npy")

    def test_exists(self, backend):
        assert not backend.exists("job0/000000/x.npy")
        backend.store("job0/000000/x.npy", np.zeros((4, 4), dtype=np.uint16))
        assert backend.exists("job0/000000/x.npy")

    def test_delete_is_idempotent(self, backend):
        backend.store("job0/000000/y.npy", np.ones((3, 3), dtype=np.uint16))
        backend.delete("job0/000000/y.npy")
        backend.delete("job0/000000/y.npy")  # should not raise

    def test_path_traversal_blocked(self, backend):
        with pytest.raises(ValueError):
            backend.store("../../etc/passwd", np.zeros((2, 2)))

    def test_concurrent_writes_to_different_paths(self, backend):
        """Multiple threads can write simultaneously without corruption."""
        errors = []

        def write(i):
            try:
                data = np.full((64, 64), i, dtype=np.uint16)
                backend.store(f"job0/{i:06d}/label.npy", data)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=write, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        for i in range(20):
            data = backend.retrieve(f"job0/{i:06d}/label.npy")
            assert data[0, 0] == i


class TestMetadataDB:
    def _make_record(self, job_id="job0", iteration=0, label="absorption"):
        return ImageRecord(
            job_id=job_id,
            camera_id="cam0",
            label=label,
            iteration=iteration,
            timestamp_ns=time.time_ns(),
            exposure_ms=1.0,
            gain=0.0,
            rate_fps=10.0,
            pixel_format="Mono16",
            width=640,
            height=480,
            storage_path=f"{job_id}/{iteration:06d}/{label}.npy",
        )

    def test_register_and_get_job(self, db):
        db.register_job("job0")
        job = db.get_job("job0")
        assert job is not None
        assert job["job_id"] == "job0"
        assert job["started_at"] is not None
        assert job["completed_at"] is None

    def test_complete_job(self, db):
        db.register_job("job0")
        db.complete_job("job0")
        job = db.get_job("job0")
        assert job["completed_at"] is not None

    def test_insert_and_get_image(self, db):
        db.register_job("job0")
        rec = self._make_record()
        db.insert_image(rec)
        fetched = db.get_image("job0", 0, "absorption")
        assert fetched is not None
        assert fetched.camera_id == "cam0"
        assert fetched.width == 640

    def test_write_once_constraint(self, db):
        db.register_job("job0")
        rec = self._make_record()
        db.insert_image(rec)
        import sqlite3
        with pytest.raises(sqlite3.IntegrityError):
            db.insert_image(rec)

    def test_mark_deleted(self, db):
        db.register_job("job0")
        db.insert_image(self._make_record())
        db.mark_deleted("job0", 0, "absorption")
        rec = db.get_image("job0", 0, "absorption")
        assert rec.is_deleted
        assert rec.deleted_at is not None

    def test_job_summary(self, db):
        db.register_job("job0")
        for i in range(5):
            db.insert_image(self._make_record(iteration=i, label="absorption"))
            db.insert_image(self._make_record(iteration=i, label="reference"))
        s = db.job_summary("job0")
        assert s["iterations_completed"] == 5
        assert s["total_images"] == 10
        assert "cam0" in s["cameras"]
        assert "absorption" in s["labels"]
        assert "reference" in s["labels"]

    def test_find_expired(self, db):
        db.register_job("job0")
        old_rec = self._make_record(iteration=0)
        old_rec.timestamp_ns = int((time.time() - 100) * 1e9)  # 100 seconds old
        db.insert_image(old_rec)

        new_rec = self._make_record(iteration=1)
        db.insert_image(new_rec)

        expired = db.find_expired(older_than_seconds=50)
        assert len(expired) == 1
        assert expired[0].iteration == 0

    def test_list_iterations(self, db):
        db.register_job("job0")
        for i in [0, 2, 5, 10]:
            db.insert_image(self._make_record(iteration=i))
        iterations = db.list_iterations("job0")
        assert iterations == [0, 2, 5, 10]


class TestWriteQueue:
    def test_writes_frames(self, backend, db):
        db.register_job("job0")
        q = WriteQueue(backend=backend, db=db, num_workers=2, maxsize=50)
        q.start()

        frames_written = 5
        for i in range(frames_written):
            data = np.full((64, 64), i, dtype=np.uint16)
            record = ImageRecord(
                job_id="job0",
                camera_id="cam0",
                label="absorption",
                iteration=i,
                timestamp_ns=time.time_ns(),
                exposure_ms=1.0,
                gain=0.0,
                rate_fps=10.0,
                pixel_format="Mono16",
                width=64,
                height=64,
                storage_path=f"job0/{i:06d}/absorption.npy",
            )
            q.submit(WriteTask(logical_path=f"job0/{i:06d}/absorption.npy", data=data, record=record))

        q.stop(timeout=10)

        assert q.stats["written"] == frames_written
        assert q.stats["dropped"] == 0

        for i in range(frames_written):
            loaded = backend.retrieve(f"job0/{i:06d}/absorption.npy")
            assert loaded[0, 0] == i

    def test_drops_when_full(self, backend, db):
        """Queue drops frames rather than blocking camera thread."""
        db.register_job("job0")
        # Tiny queue, slow "backend" not needed — just check drop counting
        q = WriteQueue(backend=backend, db=db, num_workers=1, maxsize=2)
        # Don't start — queue fills immediately
        data = np.zeros((4, 4), dtype=np.uint16)
        record = ImageRecord(
            job_id="job0", camera_id="cam0", label="x", iteration=0,
            timestamp_ns=0, exposure_ms=1, gain=0, rate_fps=1,
            pixel_format="Mono16", width=4, height=4, storage_path="job0/000000/x.npy"
        )
        # Fill the queue
        q.submit(WriteTask("job0/000000/x.npy", data, record))
        q.submit(WriteTask("job0/000001/x.npy", data, record))
        # This one should be dropped
        dropped = not q.submit(WriteTask("job0/000002/x.npy", data, record))
        assert dropped or q.stats["dropped"] >= 1
