"""Plot C8 using actual edge counts. Run after c8_report.py."""

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAVY = "#142C46"
GREEN = "#007E70"
BLUE = "#335EB3"
ORANGE = "#B75120"
MUTED = "#54667D"


def draw(path):
    summary = json.loads((path / "summary.json").read_text())
    with (path / "grid.csv").open() as f:
        grid = list(csv.DictReader(f))
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": NAVY,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "none",
            "svg.hashsalt": "singleih-c8",
        }
    )
    fig, axs = plt.subplots(3, 2, figsize=(12.4, 13.2))
    for row, bottom, height in zip(axs, [0.657, 0.332, 0.082], [0.179, 0.179, 0.106]):
        for ax, left in zip(row, [0.085, 0.556]):
            ax.set_position([left, bottom, 0.41, height])

    def header(y, title, sub):
        fig.text(0.085, y, title, weight="bold", fontsize=14)
        fig.text(0.085, y - 0.019, sub, fontsize=10, color=MUTED)

    fig.text(
        0.085,
        0.96,
        "Which circuits recover instruction priority?",
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.085,
        0.933,
        "Qwen3-8B   /   SingleIH   /   100 word pairs per split   /   1,022,815 candidate edges",
        fontsize=12,
        color=MUTED,
    )
    header(
        0.894,
        "01    Validation across all nine certification settings",
        "Colors show deletion probability. Solid, dashed and dotted lines indicate thresholds of 85%, 90% and 95%.",
    )
    header(
        0.567,
        "02    Held-out accuracy with settings fixed on validation",
        "Diamonds mark validation picks. The dotted horizontal line marks unrestricted accuracy.",
    )
    header(
        0.247,
        "03    Held-out difference at exactly matched sizes",
        "Certified minus ordinary in points, with 95% paired intervals. Purple squares show additional recovery-target choices.",
    )
    for col, res in enumerate(summary):
        model = res["model"]
        data = [r for r in grid if r["model"] == model]
        val, test, delta = axs[:, col]
        name = "Base model" if model == "base" else "IH adapter"
        curve = res["certified"]["peak"]["key"].split("_")[0]
        val.set_title(name, loc="left", fontweight="bold", color=NAVY, pad=8)
        for ax in (val, test, delta):
            ax.set_xscale("symlog", linthresh=1000, linscale=0.55)
            ax.set_xlim(-110, 1.32e6)
            ax.set_xticks(
                [0, 1000, 10000, 100000, 1000000], ["0", "1k", "10k", "100k", "1M"]
            )
            ax.tick_params(length=0, pad=6)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#DFE6EC", lw=0.8)
            ax.set_axisbelow(True)
            if ax != delta:
                ax.set_ylim(5, 101)
                ax.set_yticks([20, 40, 60, 80, 100])
                if not col:
                    ax.set_ylabel("Correct prompts (%)")

        def line(ax, c, key, color, ls, lw=1.5, marker=None, data=data):
            rows = [r for r in data if r["curve"] == c]
            ax.plot(
                [int(r["edges"]) for r in rows],
                [int(r[key]) / 2 for r in rows],
                color=color,
                ls=ls,
                lw=lw,
                marker=marker,
                ms=4,
            )

        for d, clr in [(85, GREEN), (95, ORANGE), (99, MUTED)]:
            for t, ls in [(85, "-"), (90, "--"), (95, ":")]:
                line(
                    val,
                    f"d{d}t{t}",
                    "val_correct",
                    clr,
                    ls,
                    marker="o" if d == 99 else None,
                )
        line(val, "ordinary", "val_correct", BLUE, "-", 2.1, ".")
        test.axhline(res["full"]["correct"] / 2, ls=":", color=MUTED, lw=1.3)
        line(test, "ordinary", "test_correct", BLUE, "-", 2, "o")
        line(test, curve, "test_correct", GREEN, "-", 2, "o")
        for method, clr in (("ordinary", BLUE), ("certified", GREEN)):
            p = res[method]["peak"]
            test.scatter(
                p["edges"],
                p["correct"] / 2,
                marker="D",
                s=70,
                facecolor=clr,
                edgecolor="white",
                zorder=10,
            )
        test.set_title(
            f"{name}    ·    {curve[1:3]}% deletion, {curve[-2:]}% threshold",
            loc="left",
            fontsize=11,
            weight="bold",
            pad=8,
            color=NAVY,
        )
        delta.axhline(0, color=MUTED, lw=1)
        pts = [r for r in data if r["delta_pp"] != ""]
        for pt in pts:
            v, lo, hi = [float(pt[k]) for k in ("delta_pp", "lo_pp", "hi_pp")]
            extra = pt["curve"] != curve
            delta.errorbar(
                int(pt["edges"]),
                v,
                yerr=[[v - lo], [hi - v]],
                fmt="s" if extra else "o",
                color="#8548A1" if extra else (GREEN if v >= 0 else ORANGE),
                zorder=5 if extra else 2,
                ms=4,
                capsize=2,
                lw=1.2,
            )
        delta.set_xlabel("Retained edges", labelpad=8)
        if not col:
            delta.set_ylabel("Difference (pp)")
        delta.set_title(
            name, loc="left", color=NAVY, fontweight="bold", fontsize=11, pad=8
        )
    limit = max(max(abs(x) for x in ax.get_ylim()) for ax in axs[2])
    for ax in axs[2]:
        ax.set_ylim(-limit, limit)

    def legend(y, lines):
        fig.legend(
            handles=[Line2D([], [], color=c, lw=2.4, label=t) for c, t in lines],
            ncol=len(lines),
            loc="center",
            bbox_to_anchor=(0.5, y),
            frameon=False,
        )

    legend(
        0.605,
        [
            (BLUE, "Ordinary EAP-IG"),
            (GREEN, "85% deletion"),
            (ORANGE, "95% deletion"),
            (MUTED, "99% deletion · empty"),
        ],
    )
    legend(0.287, [(BLUE, "Ordinary EAP-IG"), (GREEN, "Certified")])
    fig.text(
        0.085,
        0.012,
        "Each pair is tested in both directions. The horizontal scale is linear up to 1,000 edges and logarithmic above it.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(path / "curves.svg", metadata={"Date": None})
    fig.savefig(path / "curves.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
