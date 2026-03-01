#!/usr/bin/env python3
"""Performance sweep: run the throughput benchmark for 1–100 cameras.

For each camera count the script:
  - Builds a single-job config with N cameras (50 frames each at 10 fps)
  - Runs AcquisitionManager.run_all() and measures wall-clock time
  - Appends a row to scripts/results.csv

Results CSV columns:
  Number of Cameras, Total Frames Written, Total Write Time (s)

Run from the project root:

    python scripts/performance.py

Optional flags:
    --start N    First camera count (default 1)
    --end N      Last camera count  (default 100)
    --frames N   Frames per camera  (default 50)
    --fps N      Capture rate       (default 10)
    --output PATH  CSV file to append to (default scripts/results.csv)
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
import time
from pathlib import Path

# Allow running without install
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.acquisition.config import CameraJobConfig, JobConfig
from pipeline.acquisition.manager import AcquisitionManager


def build_job(
    num_cameras: int, num_frames: int, rate_fps: float
) -> dict[str, JobConfig]:
    """Return a single-job config with *num_cameras* cameras."""
    cameras = {
        f"cam{i}": CameraJobConfig(
            camera_id=f"cam{i}",
            exposure_ms=1.0,
            rate_fps=rate_fps,
            num_frames=num_frames,
            label=f"chan{i}",
        )
        for i in range(num_cameras)
    }
    return {"perf_job": JobConfig(job_id="perf_job", cameras=cameras)}


def run_benchmark(
    num_cameras: int,
    num_frames: int,
    rate_fps: float,
    data_dir: Path,
    queue_size: int | None = None,
) -> tuple[int, float]:
    """Run the throughput benchmark and return (total_frames_written, elapsed_seconds)."""
    num_writers = min(32, max(8, num_cameras))
    queue_size = queue_size or num_cameras * num_frames + 500

    jobs = build_job(num_cameras, num_frames, rate_fps)
    manager = AcquisitionManager(
        jobs=jobs,
        storage_root=data_dir / "images",
        db_path=data_dir / "metadata.db",
        num_writers=num_writers,
        queue_size=queue_size,
    )

    start = time.monotonic()
    manager.run_all()
    elapsed = time.monotonic() - start

    total_written = manager.write_queue.stats["written"]
    return total_written, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Throughput sweep over camera counts")
    parser.add_argument(
        "--start",
        type=int,
        default=1,
        metavar="N",
        help="First camera count (default 1)",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=100,
        metavar="N",
        help="Last camera count (default 100)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=50,
        metavar="N",
        help="Frames per camera (default 50)",
    )
    parser.add_argument(
        "--queue-size",
        type=int,
        default=200,
        metavar="N",
        help="Frames per camera (default 50)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        metavar="N",
        help="Capture rate fps (default 10)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results.csv",
        metavar="PATH",
        help="CSV file to append results to (default scripts/results.csv)",
    )
    args = parser.parse_args()

    if args.start < 1 or args.end < args.start:
        parser.error("--start must be >= 1 and --end must be >= --start")

    output: Path = args.output
    write_header = not output.exists() or output.stat().st_size == 0

    output.parent.mkdir(parents=True, exist_ok=True)

    total_runs = args.end - args.start + 1
    print(
        f"Performance sweep: {args.start}–{args.end} cameras, {args.frames} frames each at {args.fps} fps"
    )
    print(f"Results → {output}\n")

    with output.open("a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(
                [
                    "Number of Cameras",
                    "Total Frames Written",
                    "Queue Size",
                    "Total Write Time (s)",
                ]
            )

        for idx, num_cameras in enumerate(range(args.start, args.end + 1), start=1):
            data_dir = Path(tempfile.mkdtemp(prefix=f"perf_{num_cameras}cam_"))
            try:
                print(
                    f"[{idx:3d}/{total_runs}] {num_cameras:3d} cameras ... ",
                    end="",
                    flush=True,
                )
                total_frames, elapsed = run_benchmark(
                    num_cameras=num_cameras,
                    num_frames=args.frames,
                    rate_fps=args.fps,
                    queue_size=args.queue_size,
                    data_dir=data_dir,
                )
                fps = total_frames / elapsed if elapsed > 0 else 0
                print(f"{total_frames:6d} frames in {elapsed:6.2f}s ({fps:.1f} fps)")
                writer.writerow(
                    [num_cameras, total_frames, args.queue_size, f"{elapsed:.4f}"]
                )
                csvfile.flush()
            finally:
                shutil.rmtree(data_dir, ignore_errors=True)

    print(f"\nDone. Results appended to {output}")


if __name__ == "__main__":
    main()
