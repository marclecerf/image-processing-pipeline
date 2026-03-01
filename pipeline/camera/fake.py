"""FakeCamera — emulated GigE Vision camera for development and testing.

Generates synthetic Mono16 frames at the configured frame rate and delivers
them via the registered callback on a dedicated acquisition thread.  The frame
content is a Gaussian-shaped "atom cloud" blob that evolves over time so that
test images are visually distinguishable.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

from pipeline.camera.base import CameraBase, Frame, FrameCallback

logger = logging.getLogger(__name__)


class FakeCamera(CameraBase):
    """Software-emulated camera.

    Usage matches the GenICam pattern:

        cam = FakeCamera("cam0")
        cam.ExposureTime = 1000   # μs
        cam.Gain = 0.0
        cam.AcquisitionFrameRate = 10.0
        cam.apply_roi([[180, 300], [500, 1000]])
        cam.register_frame_callback(my_callback)
        cam.start_acquisition()
        ...
        cam.stop_acquisition()
    """

    # Shot noise model: sigma of gaussian noise relative to full scale
    _NOISE_FRACTION = 0.02
    # Full-scale value for Mono16
    _FULL_SCALE = 65535

    def __init__(self, camera_id: str, seed: Optional[int] = None) -> None:
        super().__init__(camera_id)
        self._rng = np.random.default_rng(seed)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_counter = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # CameraBase implementation
    # ------------------------------------------------------------------

    def start_acquisition(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError(f"{self.camera_id}: acquisition already running")
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._acquisition_loop,
            name=f"acq-{self.camera_id}",
            daemon=True,
        )
        logger.debug("%s: starting acquisition (%.1f fps)", self.camera_id, self.AcquisitionFrameRate)
        self._thread.start()

    def stop_acquisition(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                logger.warning("%s: acquisition thread did not stop cleanly", self.camera_id)
            self._thread = None
        logger.debug("%s: acquisition stopped (total frames: %d)", self.camera_id, self._frame_counter)

    def is_acquiring(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # Internal acquisition loop
    # ------------------------------------------------------------------

    def _acquisition_loop(self) -> None:
        """Run on the dedicated acquisition thread.

        Generates frames at the configured rate and calls the registered
        callback synchronously. The callback must return quickly — expensive
        work (disk I/O, heavy processing) should be dispatched to a queue.
        """
        period = 1.0 / self.AcquisitionFrameRate
        next_frame_time = time.monotonic()

        while not self._stop_event.is_set():
            frame = self._generate_frame()

            if self._callback is not None:
                try:
                    self._callback(frame)
                except Exception:
                    logger.exception("%s: frame callback raised", self.camera_id)

            # Precise timing: sleep until the next scheduled frame time
            next_frame_time += period
            sleep_for = next_frame_time - time.monotonic()
            if sleep_for > 0:
                # Use Event.wait so stop_acquisition() can interrupt the sleep
                self._stop_event.wait(timeout=sleep_for)

    def _generate_frame(self) -> Frame:
        """Produce a synthetic frame."""
        h, w = self.Height, self.Width

        # Gaussian blob that drifts slowly — visually recognisable in tests
        t = self._frame_counter * 0.05
        cy = h / 2 + (h / 6) * np.sin(t)
        cx = w / 2 + (w / 6) * np.cos(t * 0.7)
        sigma_y = h / 8 + (h / 20) * np.sin(t * 1.3)
        sigma_x = w / 8 + (w / 20) * np.cos(t * 0.9)

        ys = np.arange(h, dtype=np.float32).reshape(-1, 1)
        xs = np.arange(w, dtype=np.float32).reshape(1, -1)
        blob = np.exp(-((ys - cy) ** 2) / (2 * sigma_y**2) - ((xs - cx) ** 2) / (2 * sigma_x**2))

        # Scale to exposure (more exposure → brighter, up to saturation)
        exposure_scale = min(1.0, self.ExposureTime / 5000.0)
        signal = blob * self._FULL_SCALE * exposure_scale

        # Shot noise
        noise_sigma = self._NOISE_FRACTION * self._FULL_SCALE
        noise = self._rng.normal(0, noise_sigma, (h, w)).astype(np.float32)

        raw = np.clip(signal + noise, 0, self._FULL_SCALE).astype(np.uint16)

        with self._lock:
            fid = self._frame_counter
            self._frame_counter += 1

        return Frame(
            data=raw,
            camera_id=self.camera_id,
            timestamp_ns=time.time_ns(),
            frame_id=fid,
            exposure_ms=self.exposure_ms,
            gain=self.Gain,
            pixel_format=self.PixelFormat,
            width=w,
            height=h,
            roi=[[self.OffsetY, self.OffsetX], [self.OffsetY + h, self.OffsetX + w]]
            if (self.OffsetX or self.OffsetY)
            else None,
        )
