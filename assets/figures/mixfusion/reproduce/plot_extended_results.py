from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent.parent
data = Path(__file__).resolve().parent
quality = json.loads((data / "quality-results.json").read_text())
layers = json.loads((data / "localize-results.json").read_text())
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
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(14, 6.1), gridspec_kw={"width_ratios": [1, 1.25]}
)
fig.suptitle(
    "Expanded quality checks and numerical localization",
    fontsize=21,
    fontweight="bold",
    y=0.98,
)
fig.text(
    0.5,
    0.915,
    "Qwen-Image · source f56cd71 · BF16 · FlashAttention · reported device: NVIDIA L20X",
    ha="center",
    color="#6b7280",
    fontsize=11,
)
cases = [
    ("mixed", "mixfusion", "dense", "Mixed grids\nMixFusion / dense", orange),
    ("homogeneous", "mixfusion", "dense", "Four 768²\nMixFusion / dense", orange),
    ("homogeneous", "singleton", "dense", "Four 768²\nSingleton / batch-4", blue),
]
for i, (shape, candidate, reference, label, color) in enumerate(cases):
    values = [
        im["psnr_db"]
        for s in quality["scenarios"]
        if s["name"] == shape
        for im in s["images"]
        if im["candidate"] == candidate and im["reference"] == reference
    ]
    ax.scatter(
        i + np.linspace(-0.16, 0.16, len(values)),
        values,
        color=color,
        s=32,
        alpha=0.75,
        zorder=3,
    )
    ax.plot([i - 0.24, i + 0.24], [np.median(values)] * 2, color="#111827", lw=2)
    ax.text(
        i,
        55,
        f"{sum(v >= 25 for v in values)}/16 ≥ 25 dB",
        ha="center",
        fontsize=11,
        fontweight="bold",
    )
ax.axhline(25, ls="--", lw=1.3, color="#64748b")
ax.text(-0.4, 25.8, "Historical gate", fontsize=9, color="#64748b")
ax.set_xticks(range(3), [c[3] for c in cases])
ax.set_ylim(0, 60)
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Final image PSNR (dB)")
ax.set_title("8 prompts × 2 seeds × 2 layouts", color=blue, pad=14)
ax.grid(axis="y", alpha=0.18)
default = next(s for s in layers["scenarios"] if s["name"] == "default")
for mode, color, label in [
    ("packed_natural", orange, "Packed block outputs"),
    ("packed_teacher_forced", blue, "Each block receives dense inputs"),
]:
    run = next(r for r in default["runs"] if r["mode"] == mode)
    series = np.array(
        [
            [
                e["relative_rmse"] * 100
                for b in run["blocks"]
                if b["block"] == i
                for e in b["image_output_error"]
            ]
            for i in range(60)
        ]
    )
    bx.plot(range(60), np.median(series, axis=1), color=color, lw=2, label=label)
    bx.fill_between(
        range(60), series.min(axis=1), series.max(axis=1), color=color, alpha=0.12
    )
bx.set_ylim(bottom=0)
bx.set_xlim(0, 59)
bx.set_xlabel("Transformer block index")
bx.set_ylabel("Image-stream output relative RMSE (%)")
bx.set_title("First denoising step; four 768² images", color=blue, pad=14)
bx.grid(alpha=0.18)
bx.legend(frameon=False, loc="upper left", fontsize=10)
fig.text(
    0.04,
    0.035,
    "Left: one dot per image; black lines are medians. Right: median and min–max across four images and two CFG branches.\nSame-input block replay is a diagnostic intervention, not a quality fix. Neither panel establishes a new acceptance threshold.",
    color="#6b7280",
    fontsize=10,
)
fig.subplots_adjust(top=0.80, bottom=0.19, left=0.065, right=0.985, wspace=0.30)
for ext in ("svg", "png"):
    path = out / f"extended-validation.{ext}"
    fig.savefig(path, dpi=160, facecolor="white")
    if ext == "svg":
        path.write_text(
            "\n".join(
                line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
            )
            + "\n",
            encoding="utf-8",
        )
print("Saved extended-validation.svg/png")
