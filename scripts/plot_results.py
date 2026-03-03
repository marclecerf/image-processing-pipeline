#!/usr/bin/env python3
"""Plot frame drop rate from results.csv, grouped by queue size."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

CSV_PATH = Path(__file__).parent / "results.csv"
OUT_PATH = Path(__file__).parent / "results.png"

FRAMES_PER_CAMERA = 50

# ---------------------------------------------------------------------------
# Load and group by queue size
# ---------------------------------------------------------------------------

runs: dict[int, tuple[list, list]] = defaultdict(lambda: ([], []))

with CSV_PATH.open() as f:
    reader = csv.DictReader(f)
    for row in reader:
        n = int(row["Number of Cameras"])
        written = int(row["Total Frames Written"])
        q = int(row["Queue Size"])
        generated = n * FRAMES_PER_CAMERA
        drop_pct = (generated - written) / generated * 100
        runs[q][0].append(n)
        runs[q][1].append(drop_pct)

# Sort each series by camera count
series = {}
for q, (cams, drops) in runs.items():
    order = np.argsort(cams)
    series[q] = (np.array(cams)[order], np.array(drops)[order])

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

COLORS = {200: "#dc2626", 1000: "#2563eb"}
QUEUE_LABELS = {200: "queue = 200", 1000: "queue = 1 000"}

fig, ax = plt.subplots(figsize=(9, 5))

for q in sorted(series):
    cams, drops = series[q]
    color = COLORS.get(q, "#6b7280")
    ax.plot(cams, drops, color=color, linewidth=1.8,
            label=QUEUE_LABELS.get(q, f"queue = {q}"), zorder=2)
    ax.fill_between(cams, 0, drops, color=color, alpha=0.08, zorder=1)

ax.axhline(0, color="#374151", linewidth=0.8)
ax.set_xlabel("Number of cameras", fontsize=11)
ax.set_ylabel("Frames dropped (%)", fontsize=11)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
ax.set_xlim(left=0)
ax.set_ylim(bottom=-1)
ax.legend(fontsize=10, framealpha=0.9)
ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(
    "Frame drop rate vs camera count  ·  50 frames @ 10 fps  ·  640×480 Mono16",
    fontsize=12, y=1.01,
)

fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print(f"Saved → {OUT_PATH}")
