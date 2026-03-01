"""Abstract camera interface — mirrors the GigE Vision / GenICam callback pattern."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class Frame:
    """A single acquired frame with its metadata."""

    data: np.ndarray
    camera_id: str
    timestamp_ns: int  # nanoseconds since epoch
    frame_id: int  # monotonic counter from camera
    exposure_ms: float
    gain: float
    pixel_format: str
    width: int
    height: int
    roi: Optional[list] = None  # [[row_start, col_start], [row_end, col_end]]

    @classmethod
    def now_ns(cls) -> int:
        return time.time_ns()


# Callback type: receives a Frame, returns nothing.
FrameCallback = Callable[[Frame], None]


class CameraBase(ABC):
    """Abstract base class for cameras.

    Models the GenICam node-map pattern: settings are attributes on the camera
    object (ExposureTime, Gain, etc.) that are applied before acquisition starts.
    Frames are delivered via a registered callback — this matches the GigE Vision
    streaming model and decouples acquisition timing from the consumer.
    """

    def __init__(self, camera_id: str) -> None:
        self.camera_id = camera_id
        self._callback: Optional[FrameCallback] = None

        # GenICam-style node map (attribute-per-feature)
        self.ExposureTime: float = 1000.0  # microseconds
        self.Gain: float = 0.0  # dB
        self.AcquisitionFrameRate: float = 10.0  # fps
        self.Width: int = 640
        self.Height: int = 480
        self.PixelFormat: str = "Mono16"
        self.OffsetX: int = 0
        self.OffsetY: int = 0

    # ------------------------------------------------------------------
    # Public GenICam-like API
    # ------------------------------------------------------------------

    def register_frame_callback(self, callback: FrameCallback) -> None:
        """Register a function to be called for every acquired frame."""
        self._callback = callback

    @abstractmethod
    def start_acquisition(self) -> None:
        """Begin streaming frames to the registered callback."""

    @abstractmethod
    def stop_acquisition(self) -> None:
        """Stop streaming. Blocks until the acquisition thread has exited."""

    @abstractmethod
    def is_acquiring(self) -> bool:
        """Return True if acquisition is currently running."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def exposure_ms(self) -> float:
        return self.ExposureTime / 1000.0

    def apply_roi(self, roi: Optional[list]) -> None:
        """Set ROI from [[row_start, col_start], [row_end, col_end]]."""
        if roi is None:
            return
        (row0, col0), (row1, col1) = roi
        self.OffsetY = row0
        self.OffsetX = col0
        self.Height = row1 - row0
        self.Width = col1 - col0
