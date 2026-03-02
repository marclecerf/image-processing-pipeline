#!/usr/bin/env python3
"""perf_writers.py — sweep write-queue worker thread count.

Holds cameras, frames per camera, and fps fixed while varying ``num_writers``
from ``--start`` to ``--end``.  For each configuration records:

  num_writers, cameras, frames_per_camera, fps, total_written, dropped, elapsed_s

After the sweep the script saves a PNG plot showing throughput and drop rate
vs thread count.

Estimated runtime: ~2 s per data point (10 cameras × 20 frames @ 10 fps).
Full 1–100 sweep ≈ 3–4 minutes.

Run from the project root:

    python scripts/perf_writers.py

Optional flags:
    --start N        First thread count (default 1)
    --end N          Last thread count  (default 100)
    --cameras N      Cameras to simulate (default 10)
    --frames N       Frames per camera   (default 20)
    --fps N          Capture rate        (default 10)
    --queue-size N   Write-queue capacity (default 2000; large to avoid drop bias)
    --output PATH    CSV file to append to (default scripts/results_writers.csv)
    --plot-only      Skip benchmark, regenerate plot from existing CSV
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.acquisition.config import CameraJobConfig, JobConfig
from pipeline.acquisition.manager import AcquisitionManager

SCRIPT_DIR = Path(__file__).parent

# Default FakeCamera frame size: 640×480 Mono16 (uint16 = 2 bytes/pixel)
BYTES_PER_FRAME = 640 * 480 * 2  # 614 400 bytes

# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------


def _build_job(num_cameras: int, num_frames: int, rate_fps: float) -> dict[str, JobConfig]:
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


def run_one(
    num_writers: int,
    num_cameras: int,
    num_frames: int,
    rate_fps: float,
    queue_size: int,
    data_dir: Path,
) -> tuple[int, int, float]:
    """Run the pipeline once and return (written, dropped, elapsed_s)."""
    jobs = _build_job(num_cameras, num_frames, rate_fps)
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

    written = manager.write_queue.stats["written"]
    dropped = manager.write_queue.stats["dropped"]
    return written, dropped, elapsed


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

CSV_COLS = ["num_writers", "cameras", "frames_per_camera", "fps", "total_written", "dropped", "elapsed_s"]


def plot_results(csv_path: Path, out_path: Path) -> None:
    rows: list[dict] = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "num_writers": int(row["num_writers"]),
                    "total_written": int(row["total_written"]),
                    "dropped": int(row["dropped"]),
                    "elapsed_s": float(row["elapsed_s"]),
                    "cameras": int(row["cameras"]),
                    "frames_per_camera": int(row["frames_per_camera"]),
                }
            )

    if not rows:
        print("No data to plot.")
        return

    rows.sort(key=lambda r: r["num_writers"])
    xs = np.array([r["num_writers"] for r in rows])
    throughput = np.array(
        [r["total_written"] / r["elapsed_s"] if r["elapsed_s"] > 0 else 0 for r in rows]
    )
    mb_per_s = throughput * BYTES_PER_FRAME / 1e6
    drop_pct = np.array(
        [
            (r["dropped"] / (r["total_written"] + r["dropped"])) * 100
            if (r["total_written"] + r["dropped"]) > 0
            else 0
            for r in rows
        ]
    )

    # Infer fixed params from first row for the title
    cameras = rows[0]["cameras"]
    frames = rows[0]["frames_per_camera"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    fig.subplots_adjust(hspace=0.08)

    # --- Throughput (frames/s left axis, MB/s right axis) ---
    color_tput = "#2563eb"
    ax1.plot(xs, throughput, color=color_tput, linewidth=1.8, zorder=2)
    ax1.fill_between(xs, 0, throughput, color=color_tput, alpha=0.08, zorder=1)
    ax1.set_ylabel("Throughput (frames / s)", fontsize=11, color=color_tput)
    ax1.tick_params(axis="y", labelcolor=color_tput)
    ax1.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.0f}"))

    ax1r = ax1.twinx()
    ax1r.set_ylim(np.array(ax1.get_ylim()) * BYTES_PER_FRAME / 1e6)
    ax1r.set_ylabel("MB / s", fontsize=11, color=color_tput)
    ax1r.tick_params(axis="y", labelcolor=color_tput)
    ax1r.spines["top"].set_visible(False)
    ax1r.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.0f}"))

    # Mark the peak
    peak_idx = int(np.argmax(throughput))
    peak_mb = mb_per_s[peak_idx]
    ax1.annotate(
        f"peak {throughput[peak_idx]:.0f} fps  ({peak_mb:.0f} MB/s)\n@ {xs[peak_idx]} thread{'s' if xs[peak_idx] != 1 else ''}",
        xy=(xs[peak_idx], throughput[peak_idx]),
        xytext=(xs[peak_idx] + max(1, len(xs) // 10), throughput[peak_idx] * 0.92),
        fontsize=9,
        color=color_tput,
        arrowprops=dict(arrowstyle="->", color=color_tput, lw=1.2),
    )

    # --- Drop rate ---
    color_drop = "#dc2626"
    ax2.plot(xs, drop_pct, color=color_drop, linewidth=1.8, zorder=2)
    ax2.fill_between(xs, 0, drop_pct, color=color_drop, alpha=0.08, zorder=1)
    ax2.axhline(0, color="#374151", linewidth=0.8)
    ax2.set_xlabel("Writer threads", fontsize=11)
    ax2.set_ylabel("Frames dropped (%)", fontsize=11)
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
    ax2.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)

    if xs[-1] - xs[0] > 0:
        ax2.xaxis.set_major_locator(ticker.MultipleLocator(max(1, (xs[-1] - xs[0]) // 10)))
    ax2.set_xlim(left=max(0, xs[0] - 0.5))
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=-0.5)

    fig.suptitle(
        f"Write throughput & drop rate vs writer threads  ·  "
        f"{cameras} cameras × {frames} frames @ 10 fps  ·  640×480 Mono16",
        fontsize=11,
        y=1.01,
    )

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep writer thread count and measure AcquisitionManager throughput"
    )
    parser.add_argument("--start", type=int, default=1, metavar="N", help="First thread count (default 1)")
    parser.add_argument("--end", type=int, default=100, metavar="N", help="Last thread count (default 100)")
    parser.add_argument("--cameras", type=int, default=10, metavar="N", help="Number of cameras (default 10)")
    parser.add_argument("--frames", type=int, default=200, metavar="N", help="Frames per camera (default 20)")
    parser.add_argument("--fps", type=float, default=100., metavar="N", help="Capture rate fps (default 10)")
    parser.add_argument(
        "--queue-size",
        type=int,
        default=5000,
        metavar="N",
        help="Write-queue capacity (default 2000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "results_writers.csv",
        metavar="PATH",
        help="CSV file to append results to (default scripts/results_writers.csv)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip benchmark and regenerate plot from existing CSV",
    )
    args = parser.parse_args()

    output: Path = args.output
    plot_path = output.with_suffix(".png")

    if args.plot_only:
        if not output.exists():
            parser.error(f"--plot-only: CSV not found at {output}")
        plot_results(output, plot_path)
        return

    if args.start < 1 or args.end < args.start:
        parser.error("--start must be >= 1 and --end must be >= --start")

    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists() or output.stat().st_size == 0

    total_runs = args.end - args.start + 1
    expected_s = args.frames / args.fps
    print(
        f"Writer-thread sweep: {args.start}–{args.end} threads  "
        f"({args.cameras} cameras × {args.frames} frames @ {args.fps} fps, "
        f"queue={args.queue_size})"
    )
    print(f"Expected runtime: ~{total_runs * expected_s:.0f} s  |  Results → {output}\n")

    with output.open("a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(CSV_COLS)

        for idx, num_writers in enumerate(range(args.start, args.end + 1), start=1):
            data_dir = Path(tempfile.mkdtemp(prefix=f"perfwriters_{num_writers}t_"))
            try:
                print(
                    f"[{idx:3d}/{total_runs}]  threads={num_writers:3d} ... ",
                    end="",
                    flush=True,
                )
                written, dropped, elapsed = run_one(
                    num_writers=num_writers,
                    num_cameras=args.cameras,
                    num_frames=args.frames,
                    rate_fps=args.fps,
                    queue_size=args.queue_size,
                    data_dir=data_dir,
                )
                fps_measured = written / elapsed if elapsed > 0 else 0
                mb_per_s = written * BYTES_PER_FRAME / elapsed / 1e6 if elapsed > 0 else 0
                drop_str = f"  dropped={dropped}" if dropped else ""
                print(f"{written:5d} written in {elapsed:5.2f}s  ({fps_measured:.1f} fps, {mb_per_s:.1f} MB/s){drop_str}")
                writer.writerow(
                    [num_writers, args.cameras, args.frames, args.fps, written, dropped, f"{elapsed:.4f}"]
                )
                csvfile.flush()
            finally:
                shutil.rmtree(data_dir, ignore_errors=True)

    print(f"\nSweep complete. Generating plot ...")
    plot_results(output, plot_path)


if __name__ == "__main__":
    main()
