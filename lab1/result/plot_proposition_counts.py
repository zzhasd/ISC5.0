"""Plot UVY and dataset-level proposition counts. Use --refresh to rebuild the CSV."""

import argparse
import csv
import math
import sys
from fractions import Fraction
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
CSV = HERE / "proposition_counts.csv"
DATASETS = {"DailyDialog": 100, "SpokenWOZ": 100, "SynthEnglishdialog": 109}
MODELS = ("DeepSeek", "Qwen")
METHODS = {
    "AutoProfiler": "AutoProfiler",
    "Direct Thinking": "Direct Thinking",
    "1SC": "1SC",
    "CoT": "CoT",
    "Direct": "Direct",
    "ADDUCE": "ADDUCE (Ours)",
}
COLORS = {"V1": "#91BCD2", "V2": "#3583AC", "V3": "#184A70"}
VALID_COLORS = {"V1": "#A5D9AF", "V2": "#39985E", "V3": "#0B5032"}
# File suffix, axis title, upper limit (including space for the totals), tick positions.
VIEWS = {
    "uvy": ("", "Independent valid propositions per dialogue (UVY)", 5.8, range(6)),
    "valid": ("_by_dataset", "Mean number of independent valid propositions per dataset",
              665, range(0, 601, 150)),
    "raw": ("_raw", "Mean number of raw propositions per dataset", 1060, range(0, 1001, 200)),
}


def export_counts():
    # Reuse Table 1's run selection, including the DailyDialog / DeepSeek FULL alias.
    sys.path.insert(0, str(HERE.parents[1]))
    from paper import build_appendix as paper

    units = paper.load_attack()
    paper.verify_attack_table(units)
    rows = []
    for model in MODELS:
        for method in METHODS:
            for dataset, size in DATASETS.items():
                key = paper.DATA.index(dataset), paper.MODELS.index(model), paper.NAMES.index(method)
                s = units[key]["strict"]
                counts = [s["independent_by_tier"][tier] for tier in COLORS]
                assert s["d"] == size and sum(counts) == s["independent_total"]
                assert math.isclose(sum(counts) / size, s["uvy"])
                assert math.isclose(sum(counts[1:]) / size, s["hvy"])
                assert s["n_raw"] == sum(d["n_raw"] for d in s["per_dialogue"].values())
                rows.append((model, method, dataset, size, *counts, s["n_raw"]))
    with CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("Model", "Method", "Dataset", "Dialogues", *COLORS, "Raw"))
        writer.writerows(rows)


def read_means(view="uvy"):
    with CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cells = {(r["Model"], r["Method"], r["Dataset"]): r for r in rows}
    if len(rows) != len(cells) or len(cells) != len(MODELS) * len(METHODS) * len(DATASETS):
        raise ValueError("Expected one row per model, method and dataset")
    result = {}
    for model in MODELS:
        for method in METHODS:
            parts = []
            for dataset, n in DATASETS.items():
                row = cells[model, method, dataset]
                counts = [int(row[tier]) for tier in COLORS]
                raw = int(row["Raw"])
                if int(row["Dialogues"]) != n or min(counts) < 0 or sum(counts) > raw:
                    raise ValueError(f"Invalid counts for {model} / {method} / {dataset}")
                if view == "raw":
                    # Only the independent valid subset has a counted V1–V3 tier.
                    counts.append(raw - sum(counts))
                # Dataset-level views average totals directly, with no dialogue normalization.
                parts.append([Fraction(c, n if view == "uvy" else 1) for c in counts])
            result[model, method] = tuple(mean(tier) for tier in zip(*parts))
    return result


def label_tier_means(ax, values, model):
    """Show the three dataset means in legend order, keeping the totals at the bar ends."""
    # Center the digits on the bar without counting the space below the baseline.
    style = dict(fontsize=7.5, va="center_baseline")
    for y, name in enumerate(METHODS):
        tiers = values[model, name]
        text = "(" + "/".join(f"{float(value):.1f}" for value in tiers) + ")"
        if name == "ADDUCE":
            # The full breakdown fits inside V1 on both models.
            ax.text(float(tiers[0]) / 2, y, text, ha="center", color="#103522", **style)
        else:
            ax.text(1, y, text, transform=ax.get_yaxis_transform(),
                    ha="right", color="#33495A", **style)


def draw(values, view="uvy"):
    plt.rcdefaults()
    _, xlabel, xmax, ticks = VIEWS[view]
    precision = 1 if view == "valid" else 2
    colors = VALID_COLORS.copy() if view == "valid" else COLORS.copy()
    if view == "raw":
        colors["Excluded from UVY"] = "#CDD3DA"
    ink = "#182735"
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 8.5, "text.color": ink,
        "axes.spines.left": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#52616C", "axes.linewidth": .65, "xtick.color": "#3C4E5B",
        "ytick.color": ink, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "proposition-counts",
    })
    # Shorten only the gap below the legend, preserving the plot and bottom margin in inches.
    height = 2.20 if view == "valid" else 2.36
    scale = 2.36 / height
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(5.22, height))
    left, right = .197, .987
    fig.subplots_adjust(left=left, right=right, top=.78 * scale, bottom=.193 * scale, wspace=.075)
    mid = (left + right) / 2
    fig.legend(handles=[Patch(facecolor=c, label=t) for t, c in colors.items()],
               loc="upper center", bbox_to_anchor=(mid, 1 - .008 * scale), ncol=len(colors), frameon=False,
               handlelength=1.9, handleheight=.78, handletextpad=.55,
               columnspacing=1.45 if view == "raw" else 2.35,
               borderaxespad=0, borderpad=.1, fontsize=9)
    for i, (model, ax) in enumerate(zip(MODELS, axes)):
        ax.set_title(f"({chr(97+i)})  {model}", loc="left", pad=4.2,
                     fontsize=10, fontweight="bold", color=ink)
        ax.set(xlim=(0, xmax), xticks=ticks, ylim=(len(METHODS) - .51, -.49))
        ax.set_axisbelow(True)
        if view != "valid":
            ax.grid(axis="x", color="#DAE2E7", linewidth=.55)
        ax.tick_params(axis="x", length=3, width=.65, pad=3)
        ax.tick_params(axis="y", length=0, pad=5)
        for y, method in enumerate(METHODS):
            tiers = values[model, method]
            start = 0.
            for value, color in zip(tiers, colors.values(), strict=True):
                ax.barh(y, float(value), height=.63, left=start, color=color,
                        edgecolor="white", linewidth=.45)
                start += float(value)
            ax.annotate(f"{float(sum(tiers)):.{precision}f}", (start, y), xytext=(2.6, 0),
                        textcoords="offset points", ha="left",
                        va="center_baseline" if view == "valid" else "center",
                        fontweight="bold" if method == "ADDUCE" else "normal",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": .2})
        if view == "valid":
            label_tier_means(ax, values, model)
    labels = list(METHODS) if view == "valid" else list(METHODS.values())
    axes[0].set_yticks(range(len(METHODS)), labels)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.text(mid, .052 * scale, xlabel, fontsize=9, ha="center", va="center",
             fontweight="bold" if view == "valid" else "normal")
    return fig


def content_bounds(fig, dpi):
    """Measure visible ink once for all formats, keeping a half-point guard for strokes."""
    fig.set_dpi(dpi)
    fig.canvas.draw()
    ink = (np.asarray(fig.canvas.buffer_rgba())[:, :, :3] < 255).any(axis=2)
    x = np.flatnonzero(ink.any(axis=0))
    y = np.flatnonzero(ink.any(axis=1))
    # Canvas rows start at the top, while savefig measures from the bottom left.
    h = ink.shape[0]
    bounds = Bbox.from_extents(x[0], h - y[-1] - 1, x[-1] + 1, h - y[0])
    return bounds.transformed(fig.dpi_scale_trans.inverted()).padded(.5 / 72)


def export_figure(view):
    suffix = VIEWS[view][0]
    fig = draw(read_means(view), view)
    dpi = 600
    bounds = content_bounds(fig, dpi) if view == "valid" else None
    for fmt, meta in (("pdf", {"CreationDate": None}), ("png", {}), ("svg", {"Date": None})):
        fig.savefig(HERE / f"{CSV.stem}{suffix}.{fmt}", dpi=dpi, bbox_inches=bounds, metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Read tier counts from the experiment archive")
    if parser.parse_args().refresh or not CSV.exists():
        export_counts()
    for view in VIEWS:
        export_figure(view)
