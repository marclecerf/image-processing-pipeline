"""Tests for the camera layer."""
from __future__ import annotations

import time
import threading

import numpy as np
import pytest

from pipeline.camera.fake import FakeCamera
from pipeline.camera.base import Frame


class TestFakeCamera:
    def test_generates_correct_shape(self):
        cam = FakeCamera("cam0", seed=42)
        cam.Width = 320
        cam.Height = 240
        frames = []
        cam.register_frame_callback(frames.append)
        cam.start_acquisition()
        time.sleep(0.25)
        cam.stop_acquisition()
        assert len(frames) > 0
        for f in frames:
            assert f.data.shape == (240, 320)
            assert f.data.dtype == np.uint16

    def test_delivers_num_frames_approximately(self):
        """Camera delivers ~N frames in ~N/fps seconds."""
        cam = FakeCamera("cam0", seed=0)
        cam.AcquisitionFrameRate = 20.0
        frames = []
        cam.register_frame_callback(lambda f: frames.append(f))
        cam.start_acquisition()
        time.sleep(0.6)  # expect ~12 frames at 20 fps
        cam.stop_acquisition()
        assert 8 <= len(frames) <= 16, f"Expected ~12 frames, got {len(frames)}"

    def test_frame_metadata(self):
        cam = FakeCamera("testcam", seed=1)
        cam.ExposureTime = 2000.0  # 2 ms
        cam.Gain = 1.5
        cam.AcquisitionFrameRate = 10.0
        frames = []
        cam.register_frame_callback(frames.append)
        cam.start_acquisition()
        time.sleep(0.15)
        cam.stop_acquisition()
        assert len(frames) >= 1
        f = frames[0]
        assert f.camera_id == "testcam"
        assert f.exposure_ms == pytest.approx(2.0)
        assert f.gain == pytest.approx(1.5)
        assert f.timestamp_ns > 0

    def test_stop_is_idempotent(self):
        cam = FakeCamera("cam0")
        cam.register_frame_callback(lambda f: None)
        cam.start_acquisition()
        time.sleep(0.05)
        cam.stop_acquisition()
        cam.stop_acquisition()  # should not raise

    def test_apply_roi(self):
        cam = FakeCamera("cam0", seed=5)
        cam.apply_roi([[100, 200], [300, 700]])
        assert cam.Height == 200
        assert cam.Width == 500
        assert cam.OffsetY == 100
        assert cam.OffsetX == 200

    def test_callback_exception_does_not_crash_camera(self):
        cam = FakeCamera("cam0", seed=3)

        def bad_callback(frame):
            raise RuntimeError("intentional error")

        cam.register_frame_callback(bad_callback)
        cam.start_acquisition()
        time.sleep(0.15)
        cam.stop_acquisition()
        # Camera should still be stopped cleanly
        assert not cam.is_acquiring()

    def test_frame_ids_are_monotonic(self):
        cam = FakeCamera("cam0", seed=7)
        frames = []
        cam.register_frame_callback(frames.append)
        cam.start_acquisition()
        time.sleep(0.3)
        cam.stop_acquisition()
        ids = [f.frame_id for f in frames]
        assert ids == sorted(ids)
        assert ids == list(range(len(ids)))
