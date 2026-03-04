#!/usr/bin/env python3
"""Image Storage Pipeline — Analysis GUI.

Browse jobs, iterations, and labels stored in the pipeline database.
The job/iteration listing auto-refreshes every 3 seconds.

Run from project root:
    python scripts/gui.py
    python scripts/gui.py --data-dir ./data
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pipeline import Analysis
from pipeline.analysis import (
    ImageDeletedError,
    ImageUnavailableError,
    IterationNotFoundError,
    JobNotFoundError,
    LabelNotFoundError,
)


# ---------------------------------------------------------------------------
# DB helpers (direct sqlite3 — no Analysis needed for listing)
# ---------------------------------------------------------------------------

def _db_list_jobs(db_path: Path) -> list[dict]:
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT job_id, started_at, completed_at FROM jobs ORDER BY started_at"
        ).fetchall()
    return [dict(r) for r in rows]


def _db_list_iterations(db_path: Path, job_id: str) -> list[int]:
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT iteration FROM images"
            " WHERE job_id=? AND is_deleted=0 ORDER BY iteration",
            (job_id,),
        ).fetchall()
    return [r[0] for r in rows]


def _db_get_image_meta(db_path: Path, job_id: str, iteration: int, label: str) -> Optional[dict]:
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM images WHERE job_id=? AND iteration=? AND label=?",
            (job_id, iteration, label),
        ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class AnalysisGUI(tk.Frame):
    REFRESH_MS = 3000

    def __init__(self, master: tk.Tk, data_dir: Optional[Path] = None):
        super().__init__(master)
        self.master = master
        self.master.title("Image Pipeline — Analysis Viewer")
        self.pack(fill="both", expand=True)

        self._db_path: Optional[Path] = None
        self._storage_root: Optional[Path] = None
        self._analysis: Optional[Analysis] = None

        self._selected_job: Optional[str] = None
        self._selected_iteration: Optional[int] = None
        self._selected_label: Optional[str] = None

        self._after_id: Optional[str] = None

        self._build_ui()

        if data_dir is not None:
            self._storage_var.set(str(data_dir))
            candidate_db = data_dir / "metadata.db"
            self._db_var.set(str(candidate_db))
            if candidate_db.exists():
                self._connect()

        self._schedule_refresh()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        self._build_toolbar()

        paned = tk.PanedWindow(
            self, orient="horizontal", sashwidth=6, sashrelief="groove"
        )
        paned.pack(fill="both", expand=True, padx=4, pady=(0, 4))

        left = tk.Frame(paned, width=230)
        paned.add(left, minsize=180)
        self._build_left(left)

        right = tk.Frame(paned)
        paned.add(right, minsize=400)
        self._build_right(right)

        self._status_var = tk.StringVar(value="Not connected — use toolbar to connect.")
        tk.Label(
            self, textvariable=self._status_var, bd=1, relief="sunken",
            anchor="w", font=("TkDefaultFont", 9),
        ).pack(fill="x", side="bottom", padx=0, pady=0)

    def _build_toolbar(self):
        bar = tk.Frame(self, bd=1, relief="raised", padx=4, pady=4)
        bar.pack(fill="x", side="top", pady=(0, 2))

        tk.Label(bar, text="Storage root:").grid(row=0, column=0, sticky="e", padx=(0, 2))
        self._storage_var = tk.StringVar(value="data")
        tk.Entry(bar, textvariable=self._storage_var, width=28).grid(row=0, column=1)
        tk.Button(bar, text="Browse…", command=self._browse_storage).grid(row=0, column=2, padx=2)

        tk.Label(bar, text="DB:").grid(row=0, column=3, sticky="e", padx=(8, 2))
        self._db_var = tk.StringVar()
        tk.Entry(bar, textvariable=self._db_var, width=28).grid(row=0, column=4)
        tk.Button(bar, text="Browse…", command=self._browse_db).grid(row=0, column=5, padx=2)
        tk.Button(bar, text="Connect", command=self._connect, relief="raised").grid(row=0, column=6, padx=(6, 0))

    def _build_left(self, parent: tk.Frame):
        # --- Jobs ---
        tk.Label(parent, text="Jobs", font=("TkDefaultFont", 10, "bold")).pack(
            anchor="w", padx=6, pady=(6, 0)
        )
        jf = tk.Frame(parent)
        jf.pack(fill="both", expand=False, padx=6, pady=2)
        self._job_lb = tk.Listbox(jf, height=5, exportselection=False)
        self._job_lb.pack(side="left", fill="both", expand=True)
        sb = tk.Scrollbar(jf, orient="vertical", command=self._job_lb.yview)
        sb.pack(side="right", fill="y")
        self._job_lb.config(yscrollcommand=sb.set)
        self._job_lb.bind("<<ListboxSelect>>", self._on_job_select)

        # --- Summary ---
        tk.Label(parent, text="Summary", font=("TkDefaultFont", 9, "bold")).pack(
            anchor="w", padx=6, pady=(6, 0)
        )
        self._summary_txt = tk.Text(
            parent, height=6, state="disabled", wrap="none",
            font=("Courier", 9), bg="#f5f5f5",
        )
        self._summary_txt.pack(fill="x", padx=6, pady=2)

        # --- Iterations ---
        tk.Label(parent, text="Iterations", font=("TkDefaultFont", 10, "bold")).pack(
            anchor="w", padx=6, pady=(6, 0)
        )
        itf = tk.Frame(parent)
        itf.pack(fill="both", expand=True, padx=6, pady=2)
        self._iter_lb = tk.Listbox(itf, height=6, exportselection=False)
        self._iter_lb.pack(side="left", fill="both", expand=True)
        sb2 = tk.Scrollbar(itf, orient="vertical", command=self._iter_lb.yview)
        sb2.pack(side="right", fill="y")
        self._iter_lb.config(yscrollcommand=sb2.set)
        self._iter_lb.bind("<<ListboxSelect>>", self._on_iteration_select)

        # --- Labels ---
        tk.Label(parent, text="Labels", font=("TkDefaultFont", 10, "bold")).pack(
            anchor="w", padx=6, pady=(6, 0)
        )
        lf = tk.Frame(parent)
        lf.pack(fill="x", padx=6, pady=2)
        self._label_lb = tk.Listbox(lf, height=4, exportselection=False)
        self._label_lb.pack(side="left", fill="both", expand=True)
        sb3 = tk.Scrollbar(lf, orient="vertical", command=self._label_lb.yview)
        sb3.pack(side="right", fill="y")
        self._label_lb.config(yscrollcommand=sb3.set)
        self._label_lb.bind("<<ListboxSelect>>", self._on_label_select)

        # --- Refresh controls ---
        bf = tk.Frame(parent)
        bf.pack(fill="x", padx=6, pady=6)
        tk.Button(bf, text="Refresh Now", command=self._refresh).pack(side="left")
        self._refresh_time_var = tk.StringVar(value="")
        tk.Label(bf, textvariable=self._refresh_time_var, font=("TkDefaultFont", 8)).pack(
            side="right"
        )

    def _build_right(self, parent: tk.Frame):
        # Image display via matplotlib
        self._fig = Figure(dpi=100)
        self._ax = self._fig.add_subplot(111)
        self._ax.set_visible(False)
        self._fig.patch.set_facecolor("#2b2b2b")

        self._canvas = FigureCanvasTkAgg(self._fig, master=parent)
        self._canvas.get_tk_widget().pack(fill="both", expand=True)

        # Metadata text
        meta_frame = tk.LabelFrame(parent, text="Metadata", font=("TkDefaultFont", 9, "bold"))
        meta_frame.pack(fill="x", padx=4, pady=(2, 4))
        self._meta_txt = tk.Text(
            meta_frame, height=9, state="disabled",
            font=("Courier", 9), bg="#f5f5f5", wrap="none",
        )
        self._meta_txt.pack(fill="x", padx=2, pady=2)

    # ------------------------------------------------------------------
    # Toolbar actions
    # ------------------------------------------------------------------

    def _browse_storage(self):
        d = filedialog.askdirectory(title="Select storage root")
        if d:
            self._storage_var.set(d)
            if not self._db_var.get():
                self._db_var.set(str(Path(d) / "metadata.db"))

    def _browse_db(self):
        f = filedialog.askopenfilename(
            title="Select metadata.db",
            filetypes=[("SQLite DB", "*.db"), ("All files", "*.*")],
        )
        if f:
            self._db_var.set(f)

    def _connect(self):
        storage_str = self._storage_var.get().strip()
        db_str = self._db_var.get().strip()
        if not storage_str:
            messagebox.showerror("Connect", "Storage root is required.")
            return
        self._storage_root = Path(storage_str)
        self._db_path = Path(db_str) if db_str else self._storage_root / "metadata.db"
        if not self._db_path.exists():
            messagebox.showerror("Connect", f"Database not found:\n{self._db_path}")
            return
        self._status("Connected")
        self._refresh()

    # ------------------------------------------------------------------
    # Selection handlers
    # ------------------------------------------------------------------

    def _on_job_select(self, _event=None):
        sel = self._job_lb.curselection()
        if not sel:
            return
        job_id = self._job_lb.get(sel[0])
        if job_id == self._selected_job:
            return
        self._selected_job = job_id
        self._selected_iteration = None
        self._selected_label = None
        self._analysis = None
        self._load_job(job_id)

    def _on_iteration_select(self, _event=None):
        sel = self._iter_lb.curselection()
        if not sel:
            return
        iteration = int(self._iter_lb.get(sel[0]))
        if iteration == self._selected_iteration:
            return
        self._selected_iteration = iteration
        self._selected_label = None
        self._load_iteration(iteration)

    def _on_label_select(self, _event=None):
        sel = self._label_lb.curselection()
        if not sel:
            return
        label = self._label_lb.get(sel[0])
        self._selected_label = label
        self._load_image(label)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _refresh(self):
        """Refresh job list (and current job's iteration list) from DB."""
        if self._db_path is None or not self._db_path.exists():
            return
        try:
            jobs = _db_list_jobs(self._db_path)
        except Exception as exc:
            self._status(f"DB error: {exc}")
            return

        job_ids = [j["job_id"] for j in jobs]

        # Update listbox without losing selection
        prev = self._selected_job
        self._job_lb.delete(0, "end")
        for jid in job_ids:
            self._job_lb.insert("end", jid)

        if prev in job_ids:
            idx = job_ids.index(prev)
            self._job_lb.selection_set(idx)
            self._job_lb.see(idx)
            # Also silently refresh iteration list
            self._refresh_iterations_silent()
        elif job_ids and self._selected_job is None:
            self._job_lb.selection_set(0)
            self._on_job_select()

        self._refresh_time_var.set(datetime.now().strftime("%H:%M:%S"))
        self._status(f"Refreshed — {len(jobs)} job(s)")

    def _refresh_iterations_silent(self):
        """Update iteration list without changing iteration/label/image selection."""
        if self._db_path is None or self._selected_job is None:
            return
        try:
            iterations = _db_list_iterations(self._db_path, self._selected_job)
        except Exception:
            return

        iter_strs = [str(i) for i in iterations]
        # Rebuild list only if it changed (avoids flicker)
        current = list(self._iter_lb.get(0, "end"))
        if current == iter_strs:
            return

        prev_iter = self._selected_iteration
        self._iter_lb.delete(0, "end")
        for s in iter_strs:
            self._iter_lb.insert("end", s)

        if prev_iter is not None and str(prev_iter) in iter_strs:
            idx = iter_strs.index(str(prev_iter))
            self._iter_lb.selection_set(idx)
            self._iter_lb.see(idx)

    def _load_job(self, job_id: str):
        if self._db_path is None:
            return
        try:
            self._analysis = Analysis(
                job_id,
                storage_root=Path(self._storage_root) / "images",
                db_path=self._db_path,
                cache_size_mb=200,
            )
        except JobNotFoundError:
            self._status(f"Job not found: {job_id}")
            return
        except Exception as exc:
            self._status(f"Error loading job: {exc}")
            return

        s = self._analysis.summary()
        started = (
            datetime.fromtimestamp(s["started_at"]).strftime("%Y-%m-%d %H:%M:%S")
            if s["started_at"] else "—"
        )
        completed = (
            datetime.fromtimestamp(s["completed_at"]).strftime("%Y-%m-%d %H:%M:%S")
            if s["completed_at"] else "in progress"
        )
        lines = [
            f"job_id:     {s['job_id']}",
            f"iterations: {s['iterations_completed']}",
            f"images:     {s['total_images']}",
            f"cameras:    {', '.join(s['cameras']) or '—'}",
            f"labels:     {', '.join(s['labels']) or '—'}",
            f"started:    {started}",
            f"completed:  {completed}",
        ]
        self._set_text(self._summary_txt, "\n".join(lines))

        try:
            iterations = _db_list_iterations(self._db_path, job_id)
        except Exception as exc:
            self._status(f"Error listing iterations: {exc}")
            return

        self._iter_lb.delete(0, "end")
        for it in iterations:
            self._iter_lb.insert("end", str(it))

        if iterations:
            self._iter_lb.selection_set(0)
            self._on_iteration_select()

    def _load_iteration(self, iteration: int):
        if self._analysis is None:
            return
        try:
            accessor = self._analysis[iteration]
            labels = accessor.labels()
        except IterationNotFoundError:
            self._status(f"Iteration {iteration} not found")
            return
        except Exception as exc:
            self._status(f"Error: {exc}")
            return

        self._label_lb.delete(0, "end")
        for lbl in labels:
            self._label_lb.insert("end", lbl)

        if self._selected_label in labels:
            idx = labels.index(self._selected_label)
            self._label_lb.selection_set(idx)
            self._label_lb.see(idx)
            self._load_image(self._selected_label)
        elif labels:
            self._label_lb.selection_set(0)
            self._on_label_select()

    def _load_image(self, label: str):
        if self._analysis is None or self._selected_iteration is None:
            return
        try:
            img = self._analysis[self._selected_iteration][label]
        except ImageDeletedError as exc:
            self._set_text(self._meta_txt, f"Image deleted: {exc}")
            self._clear_image()
            return
        except (LabelNotFoundError, IterationNotFoundError, ImageUnavailableError) as exc:
            self._set_text(self._meta_txt, str(exc))
            self._clear_image()
            return
        except Exception as exc:
            self._set_text(self._meta_txt, f"Error: {exc}")
            self._clear_image()
            return

        self._display_image(img, label)
        self._set_text(self._meta_txt, self._build_meta(img, label))
        self._status(
            f"Loaded: {self._selected_job}[{self._selected_iteration}][{label!r}]  "
            f"shape={img.shape} dtype={img.dtype}"
        )

    # ------------------------------------------------------------------
    # Image / metadata rendering
    # ------------------------------------------------------------------

    def _display_image(self, img: np.ndarray, label: str):
        print("Displaying:", label)
        self._ax.clear()
        self._ax.set_visible(True)
        display = img.squeeze()
        if display.ndim == 2:
            vmin, vmax = float(display.min()), float(display.max())
            self._ax.imshow(display, cmap="gray", interpolation="nearest", vmin=vmin, vmax=vmax)
        else:
            self._ax.imshow(display, interpolation="nearest")
        self._ax.set_title(
            f"{self._selected_job} · iter {self._selected_iteration} · {label}",
            color="white", fontsize=9,
        )
        self._ax.axis("off")
        self._fig.tight_layout(pad=0.5)
        self._canvas.draw_idle()

    def _clear_image(self):
        self._ax.clear()
        self._ax.set_visible(False)
        self._canvas.draw_idle()

    def _build_meta(self, img: np.ndarray, label: str) -> str:
        lines = [
            f"job:       {self._selected_job}",
            f"iteration: {self._selected_iteration}",
            f"label:     {label}",
            f"shape:     {img.shape}",
            f"dtype:     {img.dtype}",
            f"min/max:   {int(img.min())} / {int(img.max())}",
            f"mean:      {float(img.mean()):.2f}",
            f"std:       {float(img.std()):.2f}",
        ]
        if self._db_path:
            try:
                row = _db_get_image_meta(
                    self._db_path, self._selected_job,
                    self._selected_iteration, label,
                )
                if row:
                    lines += [
                        "─" * 28,
                        f"camera_id: {row['camera_id']}",
                        f"exposure:  {row['exposure_ms']} ms",
                        f"gain:      {row['gain']}",
                        f"fps:       {row['rate_fps']}",
                        f"format:    {row['pixel_format']}",
                        f"dims:      {row['width']}×{row['height']}",
                        f"backend:   {row['backend_name']}",
                    ]
                    if row["timestamp_ns"]:
                        ts = datetime.fromtimestamp(row["timestamp_ns"] / 1e9)
                        lines.append(f"timestamp: {ts.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
                    if row["is_deleted"]:
                        lines.append(f"DELETED:   {row['deleted_at']}")
            except Exception:
                pass
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _set_text(widget: tk.Text, text: str):
        widget.config(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.config(state="disabled")

    def _status(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self._status_var.set(f"[{ts}]  {msg}")

    # ------------------------------------------------------------------
    # Auto-refresh loop
    # ------------------------------------------------------------------

    def _schedule_refresh(self):
        self._after_id = self.after(self.REFRESH_MS, self._auto_refresh)

    def _auto_refresh(self):
        self._refresh()
        self._schedule_refresh()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analysis GUI for image storage pipeline")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Data directory containing images and metadata.db (e.g. ./data)",
    )
    args = parser.parse_args()

    root = tk.Tk()
    root.geometry("1100x750")
    root.minsize(700, 500)
    AnalysisGUI(root, data_dir=args.data_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
