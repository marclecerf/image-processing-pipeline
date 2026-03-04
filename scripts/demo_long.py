#!/usr/bin/env python3
"""Demo launcher: acquisition + lifecycle policy + analysis GUI.

Starts three things concurrently:
  1. AcquisitionManager running demo_long.yaml (~5-min run, 3 cameras)
  2. BackgroundLifecycleRunner deleting images older than 1 minute (fires every 60 s)
  3. Analysis GUI (gui.py) — auto-refreshes from the same database every 3 s

The GUI auto-connects to the data directory so you can watch images accumulate
and disappear in real time as the lifecycle policy runs.

Usage
-----
    python scripts/run_demo.py                         # data stored in ./data/demo_long
    python scripts/run_demo.py --data-dir ./my_run     # custom location
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import threading
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # project root → pipeline
sys.path.insert(0, str(Path(__file__).parent))         # scripts/ → gui

import matplotlib
matplotlib.use("TkAgg")  # must be set before any other matplotlib import

from pipeline.acquisition.manager import AcquisitionManager
from pipeline.lifecycle.policy import BackgroundLifecycleRunner, LifecyclePolicy
from pipeline.storage.local import LocalStorageBackend
from gui import AnalysisGUI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_demo")

_YAML = Path(__file__).parent.parent / "jobs" / "demo_long.yaml"
_RETENTION_MINUTES = 5/60
_LIFECYCLE_INTERVAL_S = 5


# ---------------------------------------------------------------------------
# Acquisition thread
# ---------------------------------------------------------------------------

def _run_acquisition(manager: AcquisitionManager, done: threading.Event) -> None:
    try:
        logger.info("Acquisition started — running demo_long.yaml")
        manager.run_all()
        logger.info("Acquisition complete — all jobs finished")
    except Exception:
        logger.exception("Acquisition error")
    finally:
        done.set()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demo launcher: acquisition + lifecycle policy + GUI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/demo_long"),
        metavar="DIR",
        help="Directory for images and metadata.db",
    )
    parser.add_argument(
        "--cold-dir",
        type=Path,
        default=Path("data/demo_long_cold"),
        metavar="DIR",
        help="Directory for cold-storage offloaded images",
    )
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    cold_dir: Path = args.cold_dir

    for label, d in [("data", data_dir), ("cold", cold_dir)]:
        if d.exists():
            answer = input(f"Clear existing {label} directory '{d}'? [y/N] ").strip().lower()
            if answer == "y":
                shutil.rmtree(d)
                logger.info("Cleared %s", d.resolve())
            else:
                logger.info("Keeping existing %s directory.", label)

    data_dir.mkdir(parents=True, exist_ok=True)
    cold_dir.mkdir(parents=True, exist_ok=True)
    storage_root = data_dir / "images"
    db_path = data_dir / "metadata.db"

    logger.info("data dir       : %s", data_dir.resolve())
    logger.info("storage root   : %s", storage_root.resolve())
    logger.info("database       : %s", db_path.resolve())
    logger.info("cold dir       : %s", cold_dir.resolve())
    logger.info("retention      : %d minute(s)", _RETENTION_MINUTES)
    logger.info("lifecycle int  : %d s", _LIFECYCLE_INTERVAL_S)

    # -- 1. Acquisition manager ------------------------------------------
    manager = AcquisitionManager.from_yaml(
        _YAML,
        storage_root=storage_root,
        db_path=db_path,
        num_writers=4,
    )

    # -- 2. Lifecycle runner (shares manager's DB + backend) --------------
    retention_days = _RETENTION_MINUTES / (24 * 60)
    cold_backend = LocalStorageBackend(cold_dir, name="cold_local")
    policy = LifecyclePolicy(
        retention_days=retention_days,
        primary_backend=manager.backend,
        cold_backend=cold_backend,
    )
    lifecycle_runner = BackgroundLifecycleRunner(
        policy,
        manager.db,
        interval_seconds=_LIFECYCLE_INTERVAL_S,
    )
    lifecycle_runner.start()
    logger.info(
        "Lifecycle runner started (retention=%.4g days = %d min, interval=%d s)",
        retention_days, _RETENTION_MINUTES, _LIFECYCLE_INTERVAL_S,
    )

    # -- 3. Acquisition in background thread ------------------------------
    acq_done = threading.Event()
    acq_thread = threading.Thread(
        target=_run_acquisition,
        args=(manager, acq_done),
        name="acquisition",
        daemon=True,
    )
    acq_thread.start()

    # -- 4. GUI in main thread (tkinter must run on the main thread) ------
    root = tk.Tk()
    root.geometry("1100x750")
    root.minsize(700, 500)

    def _on_close() -> None:
        logger.info("GUI closing — stopping lifecycle runner…")
        lifecycle_runner.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)

    extra_backends = {"cold_local": cold_backend}
    AnalysisGUI(root, data_dir=data_dir, extra_backends=extra_backends)
    root.mainloop()

    # GUI closed — wait briefly for acquisition to finish
    logger.info("Waiting for acquisition thread to finish…")
    acq_done.wait(timeout=30)
    logger.info("Shutdown complete.")


if __name__ == "__main__":
    main()
