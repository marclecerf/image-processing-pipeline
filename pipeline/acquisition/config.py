"""Job configuration — dataclasses and YAML loader.

Job file format
---------------
Each top-level key in the YAML is a job name.  Under it, each key is a
camera ID.  Camera settings and ``num_frames``/``label`` are per-camera.

Example::

    job0:
      cam0:
        exposure_ms: 1
        rate_fps: 10
        roi: [[180, 300], [500, 1000]]
        num_frames: 1000
        label: 'absorption'
      cam1:
        exposure_ms: 10
        rate_fps: 20
        num_frames: 2000
        label: 'reference'

Iteration model
---------------
Each camera in a job acquires ``num_frames`` frames independently at its own
``rate_fps``.  The frame index (0-based) is the iteration index stored in the
schema as ``job_id/iteration/label``.  Different cameras in the same job can
have different total frame counts and frame rates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class CameraJobConfig:
    """Acquisition settings for one camera within a job."""

    camera_id: str
    exposure_ms: float
    rate_fps: float
    num_frames: int
    gain: float = 0.0
    roi: Optional[list] = None  # [[row_start, col_start], [row_end, col_end]]
    pixel_format: str = "Mono16"
    label: Optional[str] = None  # defaults to camera_id if not set

    def __post_init__(self) -> None:
        if self.label is None:
            self.label = self.camera_id
        if self.exposure_ms <= 0:
            raise ValueError(f"exposure_ms must be > 0, got {self.exposure_ms}")
        if self.rate_fps <= 0:
            raise ValueError(f"rate_fps must be > 0, got {self.rate_fps}")
        if self.num_frames <= 0:
            raise ValueError(f"num_frames must be > 0, got {self.num_frames}")

    @property
    def exposure_us(self) -> float:
        return self.exposure_ms * 1000.0


@dataclass
class JobConfig:
    """Configuration for a single acquisition job."""

    job_id: str
    cameras: dict[str, CameraJobConfig] = field(default_factory=dict)

    @property
    def camera_ids(self) -> list[str]:
        return list(self.cameras.keys())

    @property
    def labels(self) -> list[str]:
        return [c.label for c in self.cameras.values() if c.label]


def load_jobs_yaml(path: str | Path) -> dict[str, JobConfig]:
    """Parse a job YAML file and return a dict of job_id → JobConfig.

    Args:
        path: Path to the YAML file.

    Returns:
        Ordered dict of job configs keyed by job_id.

    Raises:
        ValueError: For malformed job specifications.
    """
    with open(path) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Job file must be a YAML mapping, got {type(raw)}")

    jobs: dict[str, JobConfig] = {}
    for job_id, cam_specs in raw.items():
        if not isinstance(cam_specs, dict):
            raise ValueError(f"Job {job_id!r}: expected a mapping of camera configs")
        cameras: dict[str, CameraJobConfig] = {}
        for cam_id, spec in cam_specs.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Job {job_id!r}, camera {cam_id!r}: expected a mapping")
            try:
                cfg = CameraJobConfig(
                    camera_id=cam_id,
                    exposure_ms=float(spec.get("exposure_ms", 1.0)),
                    rate_fps=float(spec.get("rate_fps", 10.0)),
                    num_frames=int(spec.get("num_frames", 100)),
                    gain=float(spec.get("gain", 0.0)),
                    roi=spec.get("roi"),
                    pixel_format=spec.get("pixel_format", "Mono16"),
                    label=spec.get("label"),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Job {job_id!r}, camera {cam_id!r}: {exc}") from exc
            cameras[cam_id] = cfg
        jobs[job_id] = JobConfig(job_id=job_id, cameras=cameras)

    return jobs
