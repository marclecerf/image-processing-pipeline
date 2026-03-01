"""Tests for the acquisition layer."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from pipeline.acquisition.config import CameraJobConfig, JobConfig, load_jobs_yaml
from pipeline.acquisition.job import JobRunner
from pipeline.acquisition.manager import AcquisitionManager


class TestJobConfig:
    def test_label_defaults_to_camera_id(self):
        cfg = CameraJobConfig(camera_id="cam0", exposure_ms=1, rate_fps=10, num_frames=5)
        assert cfg.label == "cam0"

    def test_explicit_label(self):
        cfg = CameraJobConfig(camera_id="cam0", exposure_ms=1, rate_fps=10, num_frames=5, label="absorption")
        assert cfg.label == "absorption"

    def test_invalid_exposure(self):
        with pytest.raises(ValueError):
            CameraJobConfig(camera_id="cam0", exposure_ms=-1, rate_fps=10, num_frames=5)

    def test_invalid_fps(self):
        with pytest.raises(ValueError):
            CameraJobConfig(camera_id="cam0", exposure_ms=1, rate_fps=0, num_frames=5)

    def test_invalid_num_frames(self):
        with pytest.raises(ValueError):
            CameraJobConfig(camera_id="cam0", exposure_ms=1, rate_fps=10, num_frames=0)


class TestLoadJobsYaml:
    def test_loads_demo_quick(self, tmp_path):
        yaml_content = """
job0:
  cam0:
    exposure_ms: 5
    rate_fps: 10
    num_frames: 30
    label: absorption
  cam1:
    exposure_ms: 2
    rate_fps: 10
    num_frames: 30
    label: reference
"""
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text(yaml_content)
        jobs = load_jobs_yaml(yaml_file)
        assert "job0" in jobs
        job = jobs["job0"]
        assert len(job.cameras) == 2
        assert job.cameras["cam0"].label == "absorption"
        assert job.cameras["cam1"].label == "reference"
        assert job.cameras["cam0"].rate_fps == 10.0

    def test_default_label_from_camera_id(self, tmp_path):
        yaml_content = """
background_job:
  cam4:
    exposure_ms: 1
    rate_fps: 1
    num_frames: 10
"""
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text(yaml_content)
        jobs = load_jobs_yaml(yaml_file)
        assert jobs["background_job"].cameras["cam4"].label == "cam4"

    def test_invalid_yaml_raises(self, tmp_path):
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text("not: a: valid: job: file: {}")
        with pytest.raises((ValueError, Exception)):
            load_jobs_yaml(yaml_file)


class TestJobRunner:
    def test_runs_to_completion(self, db, backend, tmp_path):
        from pipeline.storage.writer import WriteQueue

        job_config = JobConfig(
            job_id="test_job",
            cameras={
                "cam0": CameraJobConfig(
                    camera_id="cam0",
                    exposure_ms=1,
                    rate_fps=50,  # fast for quick test
                    num_frames=10,
                    label="absorption",
                ),
            },
        )

        q = WriteQueue(backend=backend, db=db, num_workers=2)
        q.start()
        runner = JobRunner(job_config=job_config, write_queue=q, db=db)
        runner.run()
        q.stop(timeout=10)

        # All frames should be stored
        summary = db.job_summary("test_job")
        assert summary["total_images"] == 10
        assert summary["completed_at"] is not None

    def test_multi_camera_job(self, db, backend):
        from pipeline.storage.writer import WriteQueue

        job_config = JobConfig(
            job_id="multi_cam",
            cameras={
                "cam0": CameraJobConfig("cam0", 1, 50, 5, label="absorption"),
                "cam1": CameraJobConfig("cam1", 1, 50, 5, label="reference"),
            },
        )

        q = WriteQueue(backend=backend, db=db, num_workers=2)
        q.start()
        runner = JobRunner(job_config=job_config, write_queue=q, db=db)
        runner.run()
        q.stop(timeout=10)

        summary = db.job_summary("multi_cam")
        assert summary["total_images"] == 10  # 5 + 5
        assert set(summary["labels"]) == {"absorption", "reference"}


class TestAcquisitionManager:
    def test_run_all_concurrent_jobs(self, tmp_path):
        yaml_content = """
job_a:
  cam0:
    exposure_ms: 1
    rate_fps: 50
    num_frames: 5
    label: abs

job_b:
  cam1:
    exposure_ms: 1
    rate_fps: 50
    num_frames: 5
    label: ref
"""
        yaml_file = tmp_path / "jobs.yaml"
        yaml_file.write_text(yaml_content)

        manager = AcquisitionManager.from_yaml(
            yaml_file, storage_root=tmp_path / "data"
        )
        manager.run_all()

        from pipeline.storage.metadata import MetadataDB
        db = manager.db
        assert db.job_summary("job_a")["total_images"] == 5
        assert db.job_summary("job_b")["total_images"] == 5

    def test_camera_serialization(self, tmp_path):
        """Jobs sharing a camera run sequentially."""
        yaml_content = """
job_a:
  cam0:
    exposure_ms: 1
    rate_fps: 50
    num_frames: 3
    label: first

job_b:
  cam0:
    exposure_ms: 1
    rate_fps: 50
    num_frames: 3
    label: second
"""
        yaml_file = tmp_path / "jobs.yaml"
        yaml_file.write_text(yaml_content)

        manager = AcquisitionManager.from_yaml(
            yaml_file, storage_root=tmp_path / "data"
        )
        manager.run_all()

        db = manager.db
        # Both jobs complete even though they share cam0
        assert db.job_summary("job_a")["total_images"] == 3
        assert db.job_summary("job_b")["total_images"] == 3
