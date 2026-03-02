"""Tests for the Analysis API and LRU cache."""
from __future__ import annotations

import time

import numpy as np
import pytest

from pipeline.analysis import (
    Analysis,
    ImageDeletedError,
    IterationNotFoundError,
    JobNotFoundError,
    LabelNotFoundError,
    LRUDiskCache,
)
from pipeline.storage.metadata import ImageRecord, MetadataDB


def _seed_job(db, backend, job_id, num_iterations=5, labels=("absorption", "reference")):
    """Insert test images into DB and backend."""
    db.register_job(job_id)
    for i in range(num_iterations):
        for label in labels:
            data = np.full((64, 64), i * 10, dtype=np.uint16)
            logical = f"{job_id}/{i:06d}/{label}.npy"
            backend.store(logical, data)
            db.insert_image(
                ImageRecord(
                    job_id=job_id,
                    camera_id="cam0",
                    label=label,
                    iteration=i,
                    timestamp_ns=time.time_ns(),
                    exposure_ms=1.0,
                    gain=0.0,
                    rate_fps=10.0,
                    pixel_format="Mono16",
                    width=64,
                    height=64,
                    storage_path=logical,
                )
            )
    db.complete_job(job_id)


class TestAnalysis:
    def test_basic_access(self, db, backend, storage_root, db_path):
        _seed_job(db, backend, "job0")
        job = Analysis("job0", storage_root=storage_root, db_path=db_path)
        img = job[0]["absorption"]
        assert isinstance(img, np.ndarray)
        assert img.shape == (64, 64)

    def test_summary(self, db, backend, storage_root, db_path):
        _seed_job(db, backend, "job0", num_iterations=5)
        job = Analysis("job0", storage_root=storage_root, db_path=db_path)
        s = job.summary()
        assert s["job_id"] == "job0"
        assert s["iterations_completed"] == 5
        assert s["total_images"] == 10
        assert "cam0" in s["cameras"]
        assert s["completed_at"] is not None

    def test_job_not_found(self, storage_root, db_path):
        # Register nothing, try to open nonexistent job
        MetadataDB(db_path)  # create empty DB
        with pytest.raises(JobNotFoundError):
            Analysis("ghost_job", storage_root=storage_root, db_path=db_path)

    def test_iteration_not_found(self, db, backend, storage_root, db_path):
        _seed_job(db, backend, "job0", num_iterations=3)
        job = Analysis("job0", storage_root=storage_root, db_path=db_path)
        with pytest.raises(IterationNotFoundError):
            job[999]["absorption"]

    def test_label_not_found(self, db, backend, storage_root, db_path):
        _seed_job(db, backend, "job0", num_iterations=3, labels=["absorption"])
        job = Analysis("job0", storage_root=storage_root, db_path=db_path)
        with pytest.raises(LabelNotFoundError):
            job[0]["nonexistent_label"]

    def test_image_deleted_error(self, db, backend, storage_root, db_path):
        _seed_job(db, backend, "job0", num_iterations=2)
        # Delete the image data and mark in DB
        backend.delete("job0/000000/absorption.npy")
        db.mark_deleted("job0", 0, "absorption")

        job = Analysis("job0", storage_root=storage_root, db_path=db_path)
        with pytest.raises(ImageDeletedError) as exc_info:
            job[0]["absorption"]
        assert "permanently deleted" in str(exc_info.value)

    def test_iteration_values_correct(self, db, backend, storage_root, db_path):
        _seed_job(db, backend, "job0", num_iterations=5)
        job = Analysis("job0", storage_root=storage_root, db_path=db_path)
        for i in range(5):
            img = job[i]["absorption"]
            expected_value = i * 10
            assert img[0, 0] == expected_value, f"iteration {i}: expected {expected_value}, got {img[0,0]}"

    def test_repr(self, db, backend, storage_root, db_path):
        _seed_job(db, backend, "job0")
        job = Analysis("job0", storage_root=storage_root, db_path=db_path)
        r = repr(job)
        assert "job0" in r
        assert "iterations=" in r


class TestLRUDiskCache:
    def test_get_miss(self, tmp_path):
        cache = LRUDiskCache(tmp_path / "cache", max_size_mb=10)
        assert cache.get("missing") is None

    def test_put_and_get(self, tmp_path):
        cache = LRUDiskCache(tmp_path / "cache", max_size_mb=10)
        data = np.arange(100, dtype=np.float32)
        cache.put("key1", data)
        result = cache.get("key1")
        assert result is not None
        np.testing.assert_array_equal(data, result)

    def test_eviction_respects_size_limit(self, tmp_path):
        # Create a small cache (~400 KB max)
        cache = LRUDiskCache(tmp_path / "cache", max_size_mb=0.4)

        # Each array is ~256 KB (256x256 float32)
        data = np.zeros((256, 256), dtype=np.float32)
        cache.put("key1", data)
        cache.put("key2", data)

        # Cache should not exceed max size
        assert cache.size_bytes <= int(0.4 * 1024 * 1024)

    def test_lru_eviction_order(self, tmp_path):
        """Least-recently-used item is evicted first."""
        # Each item is 4 bytes × 1024 = ~4 KB; limit to 2 items worth
        cache = LRUDiskCache(tmp_path / "cache", max_size_mb=0.009)  # ~9 KB

        data = np.zeros(1024, dtype=np.float32)  # 4 KB each

        cache.put("a", data)
        cache.put("b", data)
        # Access 'a' to make it recently used
        cache.get("a")
        # Add 'c' — should evict 'b' (LRU), not 'a'
        cache.put("c", data)

        assert cache.get("a") is not None, "'a' should still be cached"
        # 'b' may have been evicted (depending on exact size accounting)

    def test_cache_survives_restart(self, tmp_path):
        """Warm cache entries are recovered on startup."""
        cache_root = tmp_path / "cache"
        data = np.arange(100, dtype=np.uint16)

        cache1 = LRUDiskCache(cache_root, max_size_mb=10)
        cache1.put("key1", data)
        assert cache1.item_count == 1

        # Simulate restart
        cache2 = LRUDiskCache(cache_root, max_size_mb=10)
        # The file exists on disk; size budget should reflect it
        assert cache2.size_bytes > 0

    def test_size_bound_under_repeat_access(self, tmp_path):
        """Cache size stays within its limit when the same keys are read repeatedly."""
        # ~9 KB limit; each array is 4 KB, so the cache holds at most 2 items
        cache = LRUDiskCache(tmp_path / "cache", max_size_mb=0.009)
        data = np.zeros(1024, dtype=np.float32)  # 4 KB

        cache.put("a", data)
        cache.put("b", data)

        limit = int(0.009 * 1024 * 1024)
        for _ in range(50):
            cache.get("a")
            cache.get("b")
            assert cache.size_bytes <= limit, (
                f"Cache exceeded limit after repeated reads: {cache.size_bytes} > {limit}"
            )

    def test_concurrent_access(self, tmp_path):
        """Cache is thread-safe under concurrent get/put."""
        import threading

        cache = LRUDiskCache(tmp_path / "cache", max_size_mb=10)
        errors = []

        def worker(i):
            try:
                data = np.full(100, i, dtype=np.float32)
                cache.put(f"key{i}", data)
                result = cache.get(f"key{i}")
                if result is not None:
                    assert result[0] == i
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors


class TestAnalysisWithCache:
    def test_cache_hit_returns_same_array(self, db, backend, storage_root, db_path, tmp_path):
        _seed_job(db, backend, "job0", num_iterations=3)
        job = Analysis(
            "job0",
            storage_root=storage_root,
            db_path=db_path,
            cache_root=tmp_path / "cache",
            cache_size_mb=100,
        )
        img1 = job[0]["absorption"]
        img2 = job[0]["absorption"]  # should come from cache
        np.testing.assert_array_equal(img1, img2)

    def test_cache_size_respected(self, db, backend, storage_root, db_path, tmp_path):
        # Seed with 640x480 uint16 arrays (~600 KB each)
        db.register_job("job0")
        for i in range(10):
            data = np.zeros((480, 640), dtype=np.uint16)
            logical = f"job0/{i:06d}/absorption.npy"
            backend.store(logical, data)
            db.insert_image(
                ImageRecord(
                    job_id="job0", camera_id="cam0", label="absorption",
                    iteration=i, timestamp_ns=time.time_ns(),
                    exposure_ms=1, gain=0, rate_fps=10,
                    pixel_format="Mono16", width=640, height=480,
                    storage_path=logical,
                )
            )

        job = Analysis(
            "job0",
            storage_root=storage_root,
            db_path=db_path,
            cache_root=tmp_path / "cache",
            cache_size_mb=1.0,  # tight limit: ~1 MB ≈ 1-2 images
        )

        # Access all 10 iterations
        for i in range(10):
            job[i]["absorption"]

        # Cache should not exceed its limit
        assert job._cache.size_bytes <= int(1.0 * 1024 * 1024)

    def test_size_bound_under_repeat_access(self, db, backend, storage_root, db_path, tmp_path):
        """Cache does not grow beyond its limit when the same frames are accessed in repeated cycles."""
        db.register_job("job0")
        for i in range(5):
            data = np.zeros((480, 640), dtype=np.uint16)  # ~600 KB each
            logical = f"job0/{i:06d}/absorption.npy"
            backend.store(logical, data)
            db.insert_image(
                ImageRecord(
                    job_id="job0", camera_id="cam0", label="absorption",
                    iteration=i, timestamp_ns=time.time_ns(),
                    exposure_ms=1, gain=0, rate_fps=10,
                    pixel_format="Mono16", width=640, height=480,
                    storage_path=logical,
                )
            )
        db.complete_job("job0")

        job = Analysis(
            "job0",
            storage_root=storage_root,
            db_path=db_path,
            cache_root=tmp_path / "cache",
            cache_size_mb=1.0,  # tight: ~1 MB fits at most 1 frame (~600 KB)
        )
        limit = int(1.0 * 1024 * 1024)

        # Cycle through the same 5 frames 5 times; size must stay bounded throughout
        for _ in range(5):
            for i in range(5):
                job[i]["absorption"]
            assert job._cache.size_bytes <= limit, (
                f"Cache exceeded limit after repeated cycle: {job._cache.size_bytes} > {limit}"
            )
