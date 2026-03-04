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
from typing import Optional, Mapping

import numpy as np
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pipeline import Analysis
from pipeline.storage import StorageBackend
from pipeline.analysis import (
    ImageDeletedError,
    ImageUnavailableError,
    IterationNotFoundError,
    JobNotFoundError,
    LabelNotFoundError,
)

# ---------------------------------------------------------------------------
# Brand palette  (derived from logiqal-logo.png)
# ---------------------------------------------------------------------------
_BG        = "#1B130E"   # main window / panel background
_BG_MID    = "#241913"   # sidebar / toolbar background
_BG_WIDGET = "#2E2018"   # listbox / entry / text widget fill
_ACCENT    = "#C8211E"   # logo red
_ACCENT_HO = "#A01A17"   # hover / pressed red
_TEXT      = "#F0EAE5"   # primary text (warm off-white)
_TEXT_DIM  = "#8A7060"   # secondary / timestamp text
_SEL_BG    = "#C8211E"   # listbox selection background
_SEL_FG    = "#FFFFFF"   # listbox selection foreground
_BORDER    = "#3D2A1A"   # subtle separator

_LOGO_PATH = Path(__file__).parent / "logiqal-logo.png"
_LOGO_H    = 44          # toolbar logo height in pixels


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


def _load_logo(height: int = _LOGO_H) -> Optional[ImageTk.PhotoImage]:
    """Load and scale the logo PNG. Returns None if the file is missing."""
    if not _LOGO_PATH.exists():
        return None
    img = Image.open(_LOGO_PATH).convert("RGBA")
    aspect = img.width / img.height
    img = img.resize((int(height * aspect), height), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(img)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class AnalysisGUI(tk.Frame):
    REFRESH_MS = 3000

    def __init__(self, master: tk.Tk, data_dir: Optional[Path] = None, extra_backends: Optional[Mapping[str, StorageBackend]] = None):
        super().__init__(master, bg=_BG)
        self.master = master
        self.master.title("Logiqal — Image Pipeline Viewer")
        self.master.configure(bg=_BG)
        self.pack(fill="both", expand=True)

        self._db_path: Optional[Path] = None
        self._storage_root: Optional[Path] = None
        self._analysis: Optional[Analysis] = None
        self._extra_backends = extra_backends

        self._selected_job: Optional[str] = None
        self._selected_iteration: Optional[int] = None
        self._selected_label: Optional[str] = None

        self._after_id: Optional[str] = None
        self._logo_image: Optional[ImageTk.PhotoImage] = None  # keep reference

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
        self._build_header()
        self._build_toolbar()

        # Thin red accent separator below toolbar
        tk.Frame(self, bg=_ACCENT, height=2).pack(fill="x", side="top")

        paned = tk.PanedWindow(
            self, orient="horizontal",
            sashwidth=5, sashrelief="flat",
            bg=_BORDER,
        )
        paned.pack(fill="both", expand=True)

        left = tk.Frame(paned, width=240, bg=_BG_MID)
        paned.add(left, minsize=190)
        self._build_left(left)

        right = tk.Frame(paned, bg=_BG)
        paned.add(right, minsize=420)
        self._build_right(right)

        self._status_var = tk.StringVar(value="Not connected — use toolbar to connect.")
        tk.Label(
            self, textvariable=self._status_var,
            bg=_BG_MID, fg=_TEXT_DIM,
            anchor="w", font=("Courier", 14), padx=8, pady=3,
        ).pack(fill="x", side="bottom")

        # Thin red line above status bar
        tk.Frame(self, bg=_BORDER, height=1).pack(fill="x", side="bottom")

    def _build_header(self):
        """Logo strip at the very top."""
        hdr = tk.Frame(self, bg="#FFFFFF", pady=6, padx=10)
        hdr.pack(fill="x", side="top")

        self._logo_image = _load_logo(_LOGO_H)
        if self._logo_image:
            tk.Label(hdr, image=self._logo_image, bg="#FFFFFF", cursor="arrow").pack(side="left")
        else:
            tk.Label(
                hdr, text="logiqal", bg="#FFFFFF", fg=_BG,
                font=("Helvetica", 18, "bold"),
            ).pack(side="left")

        tk.Label(
            hdr, text="Image Pipeline Viewer",
            bg="#FFFFFF", fg=_TEXT_DIM,
            font=("Helvetica", 14),
        ).pack(side="left", padx=(16, 0))

    def _build_toolbar(self):
        """Path inputs and connect button."""
        bar = tk.Frame(self, bg=_BG_MID, padx=8, pady=6)
        bar.pack(fill="x", side="top")

        def lbl(text):
            return tk.Label(bar, text=text, bg=_BG_MID, fg=_TEXT_DIM,
                            font=("TkDefaultFont", 14))

        def entry(var, w=26):
            return tk.Entry(
                bar, textvariable=var, width=w,
                bg=_BG_WIDGET, fg=_TEXT, insertbackground=_TEXT,
                relief="flat", highlightthickness=1,
                highlightbackground=_BORDER, highlightcolor=_ACCENT,
            )

        def browse_btn(text, cmd):
            return tk.Button(
                bar, text=text, command=cmd,
                bg=_BG_WIDGET, fg=_TEXT, activebackground=_BG,
                activeforeground=_TEXT, relief="flat",
                padx=6, pady=2, cursor="hand2",
            )

        lbl("Storage root:").grid(row=0, column=0, sticky="e", padx=(0, 4))
        self._storage_var = tk.StringVar(value="data")
        entry(self._storage_var).grid(row=0, column=1, padx=(0, 2))
        browse_btn("Browse…", self._browse_storage).grid(row=0, column=2, padx=(0, 12))

        lbl("DB:").grid(row=0, column=3, sticky="e", padx=(0, 4))
        self._db_var = tk.StringVar()
        entry(self._db_var).grid(row=0, column=4, padx=(0, 2))
        browse_btn("Browse…", self._browse_db).grid(row=0, column=5, padx=(0, 12))

        tk.Button(
            bar, text="Connect", command=self._connect,
            bg=_ACCENT, fg="#FFFFFF",
            activebackground=_ACCENT_HO, activeforeground="#FFFFFF",
            relief="flat", padx=14, pady=3,
            font=("TkDefaultFont", 14, "bold"), cursor="hand2",
        ).grid(row=0, column=6)

    def _section_label(self, parent: tk.Frame, text: str):
        tk.Label(
            parent, text=text.upper(),
            bg=_BG_MID, fg=_ACCENT,
            font=("TkDefaultFont", 14, "bold"),
            padx=8, pady=6,
        ).pack(anchor="w")

    def _build_left(self, parent: tk.Frame):
        def listbox(frame, height):
            lb = tk.Listbox(
                frame, height=height, exportselection=False,
                bg=_BG_WIDGET, fg=_TEXT,
                selectbackground=_SEL_BG, selectforeground=_SEL_FG,
                activestyle="none",
                relief="flat", highlightthickness=1,
                highlightbackground=_BORDER, highlightcolor=_ACCENT,
                font=("Courier", 14),
            )
            sb = tk.Scrollbar(frame, orient="vertical", command=lb.yview,
                              bg=_BG_MID, troughcolor=_BG_WIDGET,
                              activebackground=_ACCENT)
            lb.config(yscrollcommand=sb.set)
            lb.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            return lb

        # --- Jobs ---
        self._section_label(parent, "Jobs")
        jf = tk.Frame(parent, bg=_BG_MID, padx=8, pady=2)
        jf.pack(fill="both", expand=False)
        self._job_lb = listbox(jf, 5)
        self._job_lb.bind("<<ListboxSelect>>", self._on_job_select)

        # --- Summary ---
        self._section_label(parent, "Summary")
        self._summary_txt = tk.Text(
            parent, height=7, state="disabled", wrap="none",
            font=("Courier", 14),
            bg="#000000", fg=_TEXT,
            insertbackground=_TEXT,
            relief="flat", padx=8, pady=4,
            highlightthickness=1,
            highlightbackground=_BORDER,
        )
        self._summary_txt.pack(fill="x", padx=8, pady=(0, 4))

        # --- Iterations ---
        self._section_label(parent, "Iterations")
        itf = tk.Frame(parent, bg=_BG_MID, padx=8, pady=2)
        itf.pack(fill="both", expand=True)
        self._iter_lb = listbox(itf, 6)
        self._iter_lb.bind("<<ListboxSelect>>", self._on_iteration_select)

        # --- Labels ---
        self._section_label(parent, "Labels")
        lf = tk.Frame(parent, bg=_BG_MID, padx=8, pady=2)
        lf.pack(fill="x")
        self._label_lb = listbox(lf, 4)
        self._label_lb.bind("<<ListboxSelect>>", self._on_label_select)

        # --- Refresh controls ---
        bf = tk.Frame(parent, bg=_BG_MID, padx=8, pady=8)
        bf.pack(fill="x")
        tk.Button(
            bf, text="↺  Refresh Now", command=self._refresh,
            bg=_ACCENT, fg="#FFFFFF",
            activebackground=_ACCENT_HO, activeforeground="#FFFFFF",
            relief="flat", padx=10, pady=3,
            font=("TkDefaultFont", 14, "bold"), cursor="hand2",
        ).pack(side="left")
        self._refresh_time_var = tk.StringVar(value="")
        tk.Label(
            bf, textvariable=self._refresh_time_var,
            bg=_BG_MID, fg=_TEXT_DIM,
            font=("TkDefaultFont", 14),
        ).pack(side="right")

    def _build_right(self, parent: tk.Frame):
        # matplotlib image panel
        self._fig = Figure(dpi=100)
        self._fig.patch.set_facecolor(_BG)
        self._ax = self._fig.add_subplot(111)
        self._ax.set_facecolor(_BG)
        self._ax.set_visible(False)

        self._canvas = FigureCanvasTkAgg(self._fig, master=parent)
        self._canvas.get_tk_widget().configure(bg=_BG, highlightthickness=0)
        self._canvas.get_tk_widget().pack(fill="both", expand=True)

        # Thin separator
        tk.Frame(parent, bg=_BORDER, height=1).pack(fill="x")

        # Metadata panel
        meta_hdr = tk.Frame(parent, bg=_BG_MID, pady=3)
        meta_hdr.pack(fill="x")
        tk.Label(
            meta_hdr, text="METADATA",
            bg=_BG_MID, fg=_ACCENT,
            font=("TkDefaultFont", 14, "bold"), padx=8,
        ).pack(side="left")

        self._meta_txt = tk.Text(
            parent, height=9, state="disabled",
            font=("Courier", 14),
            bg="#000000", fg=_TEXT,
            insertbackground=_TEXT,
            relief="flat", padx=8, pady=4, wrap="none",
            highlightthickness=0,
        )
        self._meta_txt.pack(fill="x")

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

        prev = self._selected_job
        self._job_lb.delete(0, "end")
        for jid in job_ids:
            self._job_lb.insert("end", jid)

        if prev in job_ids:
            idx = job_ids.index(prev)
            self._job_lb.selection_set(idx)
            self._job_lb.see(idx)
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
        if self._db_path is None or self._storage_root is None:
            return
        storage_root = self._storage_root
        try:
            self._analysis = Analysis(
                job_id,
                storage_root=storage_root / "images",
                db_path=self._db_path,
                cache_size_mb=200,
                extra_backends=self._extra_backends,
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
        self._ax.set_facecolor(_BG)
        self._ax.set_visible(True)
        display = img.squeeze()
        if display.ndim == 2:
            vmin, vmax = float(display.min()), float(display.max())
            self._ax.imshow(display, cmap="gray", interpolation="nearest", vmin=vmin, vmax=vmax)
        else:
            self._ax.imshow(display, interpolation="nearest")
        self._ax.set_title(
            f"{self._selected_job} · iter {self._selected_iteration} · {label}",
            color=_ACCENT, fontsize=14, fontweight="bold",
        )
        self._ax.axis("off")
        self._fig.tight_layout(pad=0.5)
        self._canvas.draw_idle()

    def _clear_image(self):
        self._ax.clear()
        self._ax.set_facecolor(_BG)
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
        if self._db_path and self._selected_job is not None and self._selected_iteration is not None:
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
    root.geometry("1100x780")
    root.minsize(700, 500)
    root.configure(bg=_BG)
    AnalysisGUI(root, data_dir=args.data_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
