"""JobRunner — executes a single acquisition job.

A job configures a set of cameras, starts them, and routes each acquired
frame into the WriteQueue.  Each camera runs in its own acquisition thread
(inside FakeCamera); the job runner itself runs in a job-worker thread
managed by AcquisitionManager.

Frame routing
-------------
The callback registered with each camera:
1. Computes the logical storage path: ``{job_id}/{iteration:06d}/{label}.npy``
2. Builds the ``ImageRecord`` for the metadata DB
3. Submits a ``WriteTask`` to the shared ``WriteQueue``

The callback must be fast and non-blocking — all I/O is deferred to the
writer thread pool.

Completion
----------
The runner waits until every camera has delivered its ``num_frames``.  It then
calls ``stop_acquisition()`` on each camera and marks the job complete in the
metadata DB.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from pipeline.acquisition.config import CameraJobConfig, JobConfig
from pipeline.camera.base import CameraBase, Frame
from pipeline.camera.fake import FakeCamera
from pipeline.storage.metadata import ImageRecord, MetadataDB
from pipeline.storage.writer import WriteQueue, WriteTask

logger = logging.getLogger(__name__)


class JobRunner:
    """Runs one acquisition job from start to finish.

    Usage::

        runner = JobRunner(job_config, write_queue, db)
        runner.run()  # blocks until all frames acquired
    """

    def __init__(
        self,
        job_config: JobConfig,
        write_queue: WriteQueue,
        db: MetadataDB,
        cameras: Optional[dict[str, CameraBase]] = None,
    ) -> None:
        self._config = job_config
        self._queue = write_queue
        self._db = db
        # Use provided cameras or create fresh FakeCameras
        self._cameras: dict[str, CameraBase] = cameras or {
            cam_id: FakeCamera(cam_id) for cam_id in job_config.camera_ids
        }
        # Per-camera frame counters (protected by _lock)
        self._frame_counts: dict[str, int] = {cam_id: 0 for cam_id in job_config.camera_ids}
        self._lock = threading.Lock()
        # Signalled when all cameras have reached their num_frames
        self._done_events: dict[str, threading.Event] = {
            cam_id: threading.Event() for cam_id in job_config.camera_ids
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Configure cameras, run acquisition, block until complete."""
        job_id = self._config.job_id
        logger.info("Job %r: starting (%d cameras)", job_id, len(self._cameras))

        self._db.register_job(job_id)

        for cam_id, cam_cfg in self._config.cameras.items():
            camera = self._cameras[cam_id]
            self._configure_camera(camera, cam_cfg)
            callback = self._make_callback(cam_id, cam_cfg)
            camera.register_frame_callback(callback)
            camera.start_acquisition()
            logger.debug("Job %r: camera %r started at %.1f fps", job_id, cam_id, cam_cfg.rate_fps)

        # Wait until every camera finishes its num_frames
        for cam_id, event in self._done_events.items():
            event.wait()
            logger.debug("Job %r: camera %r done", job_id, cam_id)

        # Stop all cameras
        for cam_id, camera in self._cameras.items():
            camera.stop_acquisition()

        self._db.complete_job(job_id)
        logger.info("Job %r: complete", job_id)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _configure_camera(self, camera: CameraBase, cfg: CameraJobConfig) -> None:
        """Apply GenICam-style settings to the camera node map."""
        camera.ExposureTime = cfg.exposure_us
        camera.Gain = cfg.gain
        camera.AcquisitionFrameRate = cfg.rate_fps
        camera.PixelFormat = cfg.pixel_format
        if cfg.roi:
            camera.apply_roi(cfg.roi)

    def _make_callback(self, cam_id: str, cfg: CameraJobConfig):
        """Return a frame callback closure for the given camera."""
        job_id = self._config.job_id
        label = cfg.label or cam_id
        num_frames = cfg.num_frames
        done_event = self._done_events[cam_id]

        def callback(frame: Frame) -> None:
            # Grab the current iteration index atomically
            with self._lock:
                iteration = self._frame_counts[cam_id]
                if iteration >= num_frames:
                    return  # camera may deliver one extra frame before stop
                self._frame_counts[cam_id] += 1

            logical_path = f"{job_id}/{iteration:06d}/{label}.npy"
            record = ImageRecord(
                job_id=job_id,
                camera_id=cam_id,
                label=label,
                iteration=iteration,
                timestamp_ns=frame.timestamp_ns,
                exposure_ms=frame.exposure_ms,
                gain=frame.gain,
                rate_fps=cfg.rate_fps,
                pixel_format=frame.pixel_format,
                width=frame.width,
                height=frame.height,
                storage_path=logical_path,
                roi=frame.roi,
            )
            self._queue.submit(WriteTask(logical_path=logical_path, data=frame.data, record=record))

            if iteration + 1 >= num_frames:
                done_event.set()

        return callback
