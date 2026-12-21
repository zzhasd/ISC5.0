"""Draw the paper's privacy and utility figure from joint_scores.csv files."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle


HERE = Path(__file__).resolve().parent
UTILITY_DIR = HERE.parent / "outputs" / "utility"
DEFAULT_PANELS = (
    (UTILITY_DIR / "dailydialog100_deepseek_1214_8_Algorithm_joint", "DailyDialog", "DeepSeek"),
    (UTILITY_DIR / "dailydialog100_qwen_deepseek_1214_8_Algorithm_joint", "DailyDialog", "Qwen"),
    (UTILITY_DIR / "SynthEnglishdialog_deepseek_1214_8_Algorithm_joint", "SynthEnglishdialog", "DeepSeek"),
)
METHODS = {
    "x-defense": ("TAPER (Ours)", "*", "#C92530"),
    "zero-shot": ("Zero-shot", "o", "#4F679D"),
    "no-defense": ("no-defense", "D", "#606C7B"),
    "fgaa": ("FGAA", "s", "#784C93"),
    "trace-only": ("TRACE-only", "X", "#AD5B16"),
}
OURS = "x-defense"
REFERENCE = "no-defense"
PRIVACY_AXES = (
    ("delta_vwy", "Weighted leakage reduction (%)"),
    ("delta_hvy", "V2/V3 leakage reduction (%)"),
)
SCORE_FIELDS = ("delta_vwy", "delta_hvy", "U_comp")
INK = "#202934"
MARKER_AREA = 41
TAPER_MARKER_AREA = 64


def read_scores(joint_dir):
    path = Path(joint_dir) / "joint_scores.csv"
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        missing_columns = {"method", *SCORE_FIELDS} - set(rows.fieldnames or ())
        if missing_columns:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing_columns))}")
        for row in rows:
            method = (row["method"] or "").strip().casefold().removesuffix("_1214")
            if method not in METHODS:
                continue
            if method in scores:
                raise ValueError(f"{path}: duplicate row for {METHODS[method][0]}")
            try:
                values = {field: float(row[field]) for field in SCORE_FIELDS}
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}: invalid score for {METHODS[method][0]}") from error
            if not all(0 <= value <= 1 for value in values.values()):
                raise ValueError(f"{path}: scores for {METHODS[method][0]} must be in [0, 1]")
            scores[method] = values
    missing_methods = [label for method, (label, _, _) in METHODS.items() if method not in scores]
    if missing_methods:
        raise ValueError(f"{path}: missing rows for {', '.join(missing_methods)}")
    return scores


def pareto_frontier(points):
    return sorted(
        (x, y)
        for x, y in set(points)
        if not any(px >= x and py >= y and (px > x or py > y) for px, py in points)
    )


def draw_figure(panels):
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in ("Arial", "Liberation Sans", "STIXGeneral") if name in installed_fonts),
                  "DejaVu Sans")
    matplotlib.rcParams.update({
        "font.family": family,
        "font.size": 9.5,
        "font.weight": "bold",
        "text.color": INK,
        "axes.facecolor": "white",
        "axes.grid": False,
        "axes.edgecolor": "#A0AAB5",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
    })
    nrows, ncols = len(PRIVACY_AXES), len(panels)
    # Physical dimensions in inches keep the plots square while trimming the outer spacing.
    side = 0.92557
    top_margin, bottom_margin = 0.371, 0.602
    row_gap, column_gap = 0.410, 0.26
    height = top_margin + nrows * side + (nrows - 1) * row_gap + bottom_margin
    grid_width = ncols * side + (ncols - 1) * column_gap
    left_margin, right_margin = 0.59, 0.30
    width = max(4.30, left_margin + grid_width + right_margin)
    grid_left = left_margin + (width - left_margin - right_margin - grid_width) / 2
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True, figsize=(width, height))
    fig.subplots_adjust(left=grid_left / width, right=(grid_left + grid_width) / width,
                        top=1 - top_margin / height, bottom=bottom_margin / height,
                        wspace=column_gap / side, hspace=row_gap / side)
    min_utility = min(row["U_comp"] for _, _, scores in panels for row in scores.values())
    lowest_tick = min(8, math.floor(10 * min_utility))
    markers = {}
    for method, (_, symbol, _) in METHODS.items():
        marker = MarkerStyle(symbol)
        bounds = marker.get_path().get_extents(marker.get_transform())
        markers[method] = marker.scaled(1 / max(bounds.width, bounds.height))
    draw_order = [method for method in METHODS if method != OURS] + [OURS]
    for col, (dataset, defense_model, scores) in enumerate(panels):
        top = axes[0, col]
        top.text(0.5, 1.19, dataset, transform=top.transAxes, ha="center", va="bottom", fontsize=10.7)
        top.text(0.5, 1.045, f"{defense_model} defense", transform=top.transAxes,
                 ha="center", va="bottom", color="#475669", fontsize=9.1)
        for row_index, (field, _) in enumerate(PRIVACY_AXES):
            ax = axes[row_index, col]
            points = {method: (100 * scores[method][field], scores[method]["U_comp"]) for method in METHODS}
            frontier = pareto_frontier(list(points.values()))
            xs, ys = zip(*frontier)
            ax.plot(xs, ys, color="#9CA8B4", lw=0.9, ls=(0, (3, 3)), zorder=2)
            for method in draw_order:
                _, _, color = METHODS[method]
                x, y = points[method]
                hollow = method == REFERENCE
                edge = color if hollow else "none" if method == OURS else "white"
                ax.scatter(
                    x, y, marker=markers[method], clip_on=False,
                    s=TAPER_MARKER_AREA if method == OURS else MARKER_AREA,
                    facecolors="white" if hollow else color, edgecolors=edge,
                    linewidths=0.75 if hollow else 0.55, zorder=4 if method == OURS else 3,
                )
            ax.set(xlim=(-6, 105), ylim=(max(0, lowest_tick / 10 - 0.024), 1.041),
                   xticks=(0, 25, 50, 75, 100), yticks=[k / 10 for k in range(lowest_tick, 11)])
            ax.yaxis.set_major_formatter("{x:.1f}")
            ax.tick_params(length=2.8, pad=2.8, width=0.7, labelbottom=True, labelleft=(col == 0))

    left, right = axes[0, 0].get_position().x0, axes[0, -1].get_position().x1
    plot_mid = (left + right) / 2
    for row_index, (_, title) in enumerate(PRIVACY_AXES):
        row_bottom = axes[row_index, 0].get_position().y0
        fig.text(plot_mid, row_bottom - 0.279 / height, title, ha="center", va="center", fontsize=10.2)
    plot_top, plot_bottom = axes[0, 0].get_position().y1, axes[-1, 0].get_position().y0
    fig.text(0.10 / width, (plot_top + plot_bottom) / 2, "Composite utility",
             ha="center", va="center", rotation=90, fontsize=10.2)

    handles = []
    for method, (label, _, color) in METHODS.items():
        hollow = method == REFERENCE
        edge = color if hollow else "none" if method == OURS else "white"
        handles.append(
            Line2D([], [], linestyle="none", label=label, marker=markers[method],
                   markerfacecolor="white" if hollow else color, markeredgecolor=edge,
                   markeredgewidth=0.75 if hollow else 0.55,
                   markersize=math.sqrt(TAPER_MARKER_AREA if method == OURS else MARKER_AREA))
        )
    fig.legend(handles=handles, ncols=len(handles), loc="lower center",
               bbox_to_anchor=(0.5, 0.055 / height), frameon=False, fontsize=8.8,
               borderpad=0.10, borderaxespad=0, handlelength=0.88, handletextpad=0.27,
               columnspacing=0.52)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", action="append", nargs=3, metavar=("JOINT_DIR", "DATASET", "DEFENSE_MODEL"),
                        help="Select a joint folder and give it two title lines. Repeat for additional panels. "
                             "By default, plot the three archived joint runs.")
    parser.add_argument("--output-dir", type=Path, default=HERE, help="Directory for the PDF and PNG.")
    args = parser.parse_args()
    # Keep the existing CoT figure and export its ADDUCE counterpart for the main text.
    selections = args.panel or DEFAULT_PANELS
    if not args.panel:
        adduce = [(folder.with_name(folder.name + "_prismv8.1"), dataset, model)
                  for folder, dataset, model in DEFAULT_PANELS]
        export(parser, adduce, args.output_dir, "privacy_utility_adduce")
    export(parser, selections, args.output_dir, "privacy_utility")


def export(parser, selections, output_dir, stem):
    try:
        panels = [(dataset, model, read_scores(folder)) for folder, dataset, model in selections]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    figure = draw_figure(panels)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf = output_dir / f"{stem}.pdf"
    png = output_dir / f"{stem}.png"
    figure.savefig(pdf, metadata={"Title": "Privacy and utility", "CreationDate": None})
    figure.savefig(png, dpi=400)
    plt.close(figure)
    print(pdf.resolve())
    print(png.resolve())


if __name__ == "__main__":
    main()
