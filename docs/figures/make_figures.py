"""Draw the README figures from the run results.

Every number below is copied from the RESULTS*.md and manifest.json files that the
experiment drivers write (experiments/v1 to v4 and `clinical-posttrain corpus`);
nothing is simulated. Run: python docs/figures/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
EVALS = ["MedQA (held out)", "PubMedQA (held out)", "MedMCQA dev (validation)"]
COLOR = {EVALS[0]: "#257de0", EVALS[1]: "#f47230", EVALS[2]: "#00b894"}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def _clean(ax, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- every experiment

RUNS = [  # label, (change, detectable difference, beyond it?) per eval
    ("v1  SFT MedMCQA, GRPO", [(-0.014, 0.038, 0), (-0.012, 0.024, 0), (0.004, 0.035, 0)]),
    ("v2a  GRPO only", [(0.002, 0.025, 0), (-0.003, 0.012, 0), (0.015, 0.028, 0)]),
    ("v2b  SFT + GRPO, seed 0", [(0.040, 0.038, 1), (-0.001, 0.023, 0), (0.044, 0.038, 1)]),
    ("v2b  SFT + GRPO, seed 1", [(0.024, 0.039, 0), (-0.015, 0.023, 0), (0.044, 0.038, 1)]),
    ("v3  reasoning GRPO*", [(0.020, 0.019, 1), (0.008, 0.008, 1), (0.022, 0.019, 1)]),
    ("v3b  distilled reasoning*", [(0.012, 0.038, 0), (0.016, 0.030, 0), (0.023, 0.034, 0)]),
    ("v4  v2b recipe at 7B (LoRA)", [(0.033, 0.045, 0), (0.033, 0.032, 1), (0.042, 0.046, 0)]),
]


def experiments() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    ys = list(range(len(RUNS)))[::-1]
    for k, (ax, ev) in enumerate(zip(axes, EVALS, strict=True)):
        _clean(ax)
        for y, (_, vals) in zip(ys, RUNS, strict=True):
            d, mdd, real = vals[k]
            ax.barh(y, 2 * mdd, left=-mdd, height=0.62, color="#f1f1f1", zorder=1)
            ax.barh(
                y, d, height=0.42, color=COLOR[ev] if real else SURFACE,
                edgecolor=COLOR[ev], linewidth=1.6, zorder=2,
            )  # fmt: skip
            ax.text(
                d + (0.003 if d >= 0 else -0.003), y, f"{d:+.3f}", va="center",
                ha="left" if d >= 0 else "right", fontsize=8.5, color=INK, zorder=3,
            )  # fmt: skip
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_xlim(-0.06, 0.075)
        ax.set_xticks([-0.05, 0, 0.05], ["-0.05", "0", "+0.05"])
        ax.set_title(ev, loc="left")
        ax.set_xlabel("change vs starting model")
    axes[0].set_yticks(ys, [r[0] for r in RUNS])
    fig.suptitle(
        "Final checkpoint vs start, every run. Grey band: paired detectable difference "
        "(alpha 0.05, power 0.8). Filled: beyond it.",
        x=0.01, ha="left", fontsize=10, color=INK2,
    )  # fmt: skip
    fig.text(
        0.01, 0.005,
        "*v3 and v3b are scored under the reasoning prompt against the starting model "
        "under that prompt. v4 starts from Qwen2.5-7B-Instruct, the rest from 1.5B.",
        fontsize=8.5, color=INK2,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "experiments.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- v4 checkpoints

V4_STEPS = [0, 81, 162, 243, 324, 405, 486, 567, 648, 729, 810, 813,
            863, 913, 963, 1013, 1063, 1113, 1163, 1213, 1263, 1313]  # fmt: skip
V4 = {
    EVALS[0]: [0.604, 0.583, 0.585, 0.607, 0.608, 0.604, 0.639, 0.639, 0.627, 0.631, 0.632,
               0.633, 0.629, 0.619, 0.615, 0.604, 0.633, 0.597, 0.628, 0.599, 0.623, 0.637],
    EVALS[1]: [0.734, 0.713, 0.739, 0.766, 0.756, 0.756, 0.752, 0.759, 0.756, 0.762, 0.762,
               0.762, 0.768, 0.764, 0.772, 0.746, 0.767, 0.700, 0.761, 0.764, 0.765, 0.766],
    EVALS[2]: [0.562, 0.544, 0.561, 0.574, 0.592, 0.589, 0.608, 0.605, 0.599, 0.605, 0.607,
               0.606, 0.589, 0.605, 0.613, 0.585, 0.599, 0.579, 0.598, 0.583, 0.605, 0.605],
}  # fmt: skip


def v4_checkpoints() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.4))
    _clean(ax, "y")
    ax.axvspan(813, 1313, color="#f6f6f6", zorder=0)
    ax.text(400, 0.795, "SFT (LoRA, 2 GPUs)", ha="center", color=INK2, fontsize=9)
    ax.text(1063, 0.795, "GRPO", ha="center", color=INK2, fontsize=9)
    for ev, ys in V4.items():
        ax.plot(V4_STEPS, ys, color=COLOR[ev], linewidth=2, marker="o", markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=1, label=ev, zorder=3)  # fmt: skip
        ax.text(1330, ys[-1], ev.split(" (")[0], va="center", fontsize=9, color=INK)
    ax.annotate(
        "one-checkpoint drop: 0.767 to 0.700, back to 0.761",
        xy=(1113, 0.700), xytext=(860, 0.665), fontsize=8.5, color=INK,
        arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8},
    )  # fmt: skip
    ax.set_xlim(-20, 1450)
    ax.set_ylim(0.52, 0.81)
    ax.set_xlabel("training step (SFT steps, then GRPO steps)")
    ax.set_ylabel("accuracy, mean of 3 seeds")
    ax.set_title(
        "v4: Qwen2.5-7B-Instruct, every checkpoint scored. SFT gives the gain; GRPO adds variance.",
        loc="left",
    )
    ax.legend(frameon=False, loc="lower right", fontsize=8.5, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "v4-checkpoints.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- v3b reasoning

V3B_STEPS = [0, 48, 96, 144, 192, 240, 288, 336, 384, 432, 480, 481,
             531, 581, 631, 681, 731, 781, 831, 881, 931, 981]  # fmt: skip
V3B_MEDQA = [0.439, 0.425, 0.439, 0.429, 0.435, 0.435, 0.431, 0.435, 0.437, 0.441, 0.439,
             0.435, 0.433, 0.428, 0.439, 0.440, 0.443, 0.438, 0.431, 0.446, 0.439, 0.451]  # fmt: skip
V3B_WORDS = [16, 54, 59, 56, 54, 56, 57, 56, 56, 56, 56,
             56, 56, 59, 58, 60, 63, 62, 62, 62, 62, 62]  # fmt: skip


def v3b_reasoning() -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    for ax in (top, bottom):
        _clean(ax, "y")
        ax.axvspan(481, 981, color="#f6f6f6", zorder=0)
    blue = COLOR[EVALS[0]]
    top.plot(V3B_STEPS, V3B_WORDS, color=INK2, linewidth=2, marker="o", markersize=4)
    top.set_ylabel("words of reasoning\nbefore the answer")
    top.set_ylim(0, 75)
    top.text(240, 66, "SFT on 7,688 7B-written answers", ha="center", color=INK2, fontsize=9)
    top.text(731, 66, "GRPO, reasoning reward, KL 0.04", ha="center", color=INK2, fontsize=9)
    top.set_title(
        "v3b (1.5B): the reasoning is kept, but MedQA does not move beyond noise",
        loc="left",
    )
    bottom.plot(V3B_STEPS, V3B_MEDQA, color=blue, linewidth=2, marker="o", markersize=4)
    bottom.axhline(0.483, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    bottom.text(990, 0.4835, "same model, answering\nwith the letter only: 0.483",
                fontsize=8.5, color=INK, va="bottom", ha="right")  # fmt: skip
    bottom.set_ylim(0.40, 0.50)
    bottom.set_ylabel("MedQA accuracy\n(reasoning prompt)")
    bottom.set_xlabel("training step")
    fig.tight_layout()
    fig.savefig(OUT / "v3b-reasoning.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- corpus

CORPUS = [  # PubMed corpus-v2 manifest: 100 baseline files spread over all of PubMed
    ("excluded topics", 256_551),
    ("not English (article language)", 117_444),
    ("too short or too long", 19_209),
    ("retraction, erratum, concern notices", 6_800),
    ("near duplicate (MinHash)", 285),
    ("shares a 13-gram with an eval item", 138),
    ("exact duplicate", 131),
]


def corpus() -> None:
    fig, ax = plt.subplots(figsize=(10, 3.9))
    _clean(ax)
    labels = [c[0] for c in CORPUS][::-1]
    vals = [c[1] for c in CORPUS][::-1]
    ax.barh(labels, vals, height=0.6, color="#257de0")
    for y, v in enumerate(vals):
        ax.text(v + 2500, y, f"{v:,}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 300_000)
    ax.set_xlabel("abstracts removed")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_title(
        "PubMed corpus (100 baseline files): 2,127,464 abstracts in, 1,726,906 kept.\n"
        "All 74 PubMedQA source abstracts that reached the eval check were removed.",
        loc="left", fontsize=10,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "corpus.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    experiments()
    v4_checkpoints()
    v3b_reasoning()
    corpus()
    print("written:", sorted(p.name for p in OUT.glob("*.png")))
