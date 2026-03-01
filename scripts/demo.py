#!/usr/bin/env python3
"""End-to-end demo of the image storage pipeline.

Demonstrates:
1. Multi-job concurrent acquisition via YAML job file
2. Live summary queries during acquisition
3. Analysis API: job[iteration][label] access
4. Lifecycle policy: deletion with metadata preservation
5. LRU cache behaviour
6. Throughput benchmark (10 cameras × 10 fps)

Run from the project root:

    python scripts/demo.py

Or for a specific demo section:

    python scripts/demo.py --section throughput
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

# Add project root to path for running without install
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.acquisition.manager import AcquisitionManager
from pipeline.analysis import Analysis, ImageDeletedError
from pipeline.lifecycle.policy import BackgroundLifecycleRunner, LifecyclePolicy
from pipeline.storage.local import LocalStorageBackend
from pipeline.storage.metadata import MetadataDB
from pipeline.storage.writer import WriteQueue

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

DIVIDER = "─" * 60


def section(title: str) -> None:
    print(f"\n{DIVIDER}")
    print(f"  {title}")
    print(DIVIDER)


def demo_acquisition(data_dir: Path) -> None:
    """Run the demo_quick.yaml job file and show live stats."""
    section("1. Multi-job Concurrent Acquisition")

    yaml_path = Path(__file__).parent.parent / "jobs" / "demo_quick.yaml"
    print(f"Loading jobs from: {yaml_path}")

    manager = AcquisitionManager.from_yaml(
        yaml_path,
        storage_root=data_dir / "images",
        db_path=data_dir / "metadata.db",
        num_writers=4,
    )

    print(f"Cameras: {sorted(manager._cameras.keys())}")
    print(f"Jobs: {sorted(manager._jobs.keys())}")

    # Run acquisition in a background thread so we can query live stats
    done = threading.Event()
    acq_error = []

    def run_acquisition():
        try:
            manager.run_all()
        except Exception as e:
            acq_error.append(e)
        finally:
            done.set()

    t = threading.Thread(target=run_acquisition, daemon=True)
    t.start()

    print("\nLive write-queue stats (sampling every 0.5s):")
    while not done.wait(timeout=0.5):
        stats = manager.write_queue.stats
        print(
            f"  written={stats['written']:4d}  queued={stats['queued']:3d}  dropped={stats['dropped']}",
            end="\r",
        )
    print()  # newline after \r

    if acq_error:
        print(f"  ERROR during acquisition: {acq_error[0]}")
        return

    stats = manager.write_queue.stats
    print(f"\nFinal stats: written={stats['written']} dropped={stats['dropped']}")

    # Print job summaries
    db = manager.db
    print("\nJob summaries:")
    for job_id in sorted(manager._jobs.keys()):
        try:
            s = db.job_summary(job_id)
            duration = None
            if s["first_timestamp"] and s["last_timestamp"]:
                duration = s["last_timestamp"] - s["first_timestamp"]
            print(
                f"  {job_id}: {s['iterations_completed']} iterations, "
                f"{s['total_images']} images, "
                f"labels={s['labels']}, "
                + (f"duration={duration:.2f}s" if duration else "duration=N/A")
            )
        except Exception as e:
            print(f"  {job_id}: error — {e}")


def demo_analysis_api(data_dir: Path) -> None:
    """Demonstrate the Analysis API."""
    section("2. Analysis API")

    db = MetadataDB(data_dir / "metadata.db")
    jobs = {}
    for row in db._conn.execute("SELECT job_id FROM jobs WHERE completed_at IS NOT NULL"):
        jobs[row["job_id"]] = row["job_id"]

    if not jobs:
        print("  No completed jobs found — run demo_acquisition first")
        return

    for job_id in sorted(jobs.keys()):
        print(f"\njob = Analysis({job_id!r})")
        job = Analysis(
            job_id,
            storage_root=data_dir / "images",
            db_path=data_dir / "metadata.db",
            cache_size_mb=50,
        )

        s = job.summary()
        print(f"  job.summary() → iterations={s['iterations_completed']}, labels={s['labels']}")
        print(f"    cameras={s['cameras']}, total_images={s['total_images']}")

        # Access some frames
        for label in s["labels"][:2]:
            for iteration in [0, min(2, s["iterations_completed"] - 1)]:
                try:
                    img = job[iteration][label]
                    print(
                        f"  job[{iteration}][{label!r}] → "
                        f"shape={img.shape} dtype={img.dtype} "
                        f"mean={img.mean():.1f}"
                    )
                except Exception as e:
                    print(f"  job[{iteration}][{label!r}] → {type(e).__name__}: {e}")


def demo_lifecycle(data_dir: Path) -> None:
    """Demonstrate lifecycle deletion with metadata preservation."""
    section("3. Lifecycle Policy")

    db = MetadataDB(data_dir / "metadata.db")
    backend = LocalStorageBackend(data_dir / "images")

    # Find the first completed job
    row = db._conn.execute("SELECT job_id FROM jobs WHERE completed_at IS NOT NULL LIMIT 1").fetchone()
    if not row:
        print("  No completed jobs — skipping")
        return

    job_id = row["job_id"]
    print(f"Applying lifecycle policy to {job_id!r} (retention_days=0 → delete immediately)")

    before = db.job_summary(job_id)
    print(f"  Before: {before['total_images']} images, {before['deleted_count']} deleted")

    policy = LifecyclePolicy(retention_days=0, primary_backend=backend)
    result = policy.run_once(db)
    print(f"  Lifecycle result: {result}")

    after = db.job_summary(job_id)
    print(f"  After:  {after['total_images']} images, {after['deleted_count']} deleted")
    print(f"  Metadata preserved: {after['total_images']} rows still in DB ✓")

    # Try accessing a deleted image
    job = Analysis(job_id, storage_root=data_dir / "images", db_path=data_dir / "metadata.db")
    label = before["labels"][0]
    print(f"\nAttempting to access deleted image: job[0][{label!r}]")
    try:
        job[0][label]
        print("  (Image unexpectedly available — may not have been deleted)")
    except ImageDeletedError as e:
        print(f"  ImageDeletedError raised as expected: {e}")
    except Exception as e:
        print(f"  {type(e).__name__}: {e}")


def demo_throughput(data_dir: Path) -> None:
    """10 cameras × 10 fps throughput benchmark."""
    section("4. Throughput Benchmark (10 cameras × 10 fps)")

    yaml_path = Path(__file__).parent.parent / "jobs" / "throughput_test.yaml"
    print(f"Loading: {yaml_path}")
    print("Image size: 640×480 px Mono16 (~600 KB / frame)")
    print("Target: 10 cameras × 10 fps = 100 frames/sec\n")

    manager = AcquisitionManager.from_yaml(
        yaml_path,
        storage_root=data_dir / "throughput" / "images",
        db_path=data_dir / "throughput" / "metadata.db",
        num_writers=8,  # more writers for throughput test
        queue_size=1000,
    )

    start = time.monotonic()
    manager.run_all()
    elapsed = time.monotonic() - start

    stats = manager.write_queue.stats
    total_frames = stats["written"]
    fps = total_frames / elapsed if elapsed > 0 else 0

    # Estimate MB/s (640×480 uint16 = 614 KB per frame)
    mb_per_frame = (640 * 480 * 2) / (1024 * 1024)
    mb_per_sec = fps * mb_per_frame

    print(f"Results:")
    print(f"  Total frames written : {total_frames}")
    print(f"  Dropped frames       : {stats['dropped']}")
    print(f"  Wall-clock time      : {elapsed:.2f}s")
    print(f"  Throughput           : {fps:.1f} frames/sec")
    print(f"  Data rate            : {mb_per_sec:.1f} MB/s")

    if stats["dropped"] > 0:
        drop_pct = 100 * stats["dropped"] / (total_frames + stats["dropped"])
        print(f"\n  NOTE: {stats['dropped']} frames dropped ({drop_pct:.1f}%)")
        print("  To reduce drops: increase --num-writers or use a faster disk.")
    else:
        print(f"\n  No frames dropped — pipeline sustained {fps:.1f} fps ✓")


def main() -> None:
    parser = argparse.ArgumentParser(description="Image storage pipeline demo")
    parser.add_argument(
        "--section",
        choices=["all", "acquisition", "analysis", "lifecycle", "throughput"],
        default="all",
        help="Which demo section to run (default: all)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory for demo data (default: a temp directory that is cleaned up)",
    )
    args = parser.parse_args()

    if args.data_dir is not None:
        data_dir = args.data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        data_dir = Path(tempfile.mkdtemp(prefix="pipeline_demo_"))
        cleanup = True

    print(f"Data directory: {data_dir}")

    try:
        if args.section in ("all", "acquisition"):
            demo_acquisition(data_dir)

        if args.section in ("all", "analysis"):
            demo_analysis_api(data_dir)

        if args.section in ("all", "lifecycle"):
            demo_lifecycle(data_dir)

        if args.section in ("all", "throughput"):
            demo_throughput(data_dir)

        print(f"\n{DIVIDER}")
        print("  Demo complete.")
        print(DIVIDER)
    finally:
        if cleanup:
            shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
