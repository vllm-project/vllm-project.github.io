"""Render the HTTP and independent trace figure from published JSON data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
http = json.loads((ROOT / "serving-unprofiled-summary.json").read_text())["http"]
trace = json.loads((ROOT / "serving-summary.json").read_text())["trace"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
blue, orange = "#2563eb", "#ea580c"
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.1))
fig.suptitle(
    "Mixed batches change where requests spend time",
    fontsize=21,
    fontweight="bold",
    y=0.98,
)
fig.text(
    0.5,
    0.915,
    "Qwen-Image · source f56cd71 · TP1 · eager BF16 · concurrency = batch cap = 4",
    ha="center",
    color="#6b7280",
    fontsize=11,
)
sizes = [512, 768, 1024, 1536]
for mode, color, offset, label in [
    ("dense", blue, -0.09, "Dense"),
    ("mixfusion", orange, 0.09, "MixFusion"),
]:
    for round_id, marker in [(0, "o"), (1, "s")]:
        leg = next(s for s in http if s["name"] == f"round{round_id}-{mode}")
        medians = [leg["by_resolution"][str(s)]["p50"] for s in sizes]
        ax.plot(
            np.arange(4) + offset,
            medians,
            marker=marker,
            color=color,
            lw=1.2,
            ls="-" if round_id == 0 else "--",
            alpha=0.85,
            label=f"{label}, round {round_id + 1}",
            markersize=7,
        )
ax.set_xticks(
    range(4), ["512²\nn = 5", "768²\nn = 10", "1024²\nn = 14", "1536²\nn = 3"]
)
ax.set_ylim(bottom=0)
ax.set_ylabel("HTTP E2E median (seconds)")
ax.set_title("Unprofiled serving: latency by resolution", color=blue, pad=14)
ax.grid(axis="y", alpha=0.18)
ax.legend(frameon=False, fontsize=9, loc="upper left")
for item, color, shift, label in [
    (trace[0], blue, -0.18, "Dense: 245 executions"),
    (trace[1], orange, 0.18, "MixFusion: 93 executions"),
]:
    counts = item["batch_size_histogram"]
    values = [
        100 * counts.get(str(size), 0) / item["schedule_calls"] for size in range(1, 5)
    ]
    bars = bx.bar(
        np.arange(1, 5) + shift, values, 0.34, color=color, label=label, alpha=0.88
    )
    for bar, value in zip(bars, values):
        if value:
            bx.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.5,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )
bx.set_xticks(range(1, 5))
bx.set_xlabel("Requests in a batch execution")
bx.set_ylabel("Share of batch executions (%)")
bx.set_ylim(0, 100)
bx.set_title("Separate trace: effective batch sizes", color=blue, pad=14)
bx.grid(axis="y", alpha=0.18)
bx.set_axisbelow(True)
bx.legend(frameon=False, fontsize=10, loc="upper right")
fig.text(
    0.05,
    0.035,
    "Left: two 32-request replays per mode; n is requests per resolution per replay. No pipeline profiler.\n"
    "Right: independent instrumented replay, 12 requests and 300 request steps per mode; counts are not time-weighted.",
    color="#6b7280",
    fontsize=10,
)
fig.subplots_adjust(top=0.80, bottom=0.20, left=0.065, right=0.985, wspace=0.26)
for extension in ("svg", "png"):
    path = ROOT.parent / f"fresh-serving.{extension}"
    fig.savefig(path, dpi=160, facecolor="white")
    if extension == "svg":
        path.write_text(
            "\n".join(
                line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
            )
            + "\n",
            encoding="utf-8",
        )
print("Saved fresh-serving.svg/png")
