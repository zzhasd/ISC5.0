"""Draw the stacked TAPER overview from counts by value tier using Matplotlib.

Run this script to export Figure 5(b) in PNG, PDF and SVG next to the script.
The paper builder checks the counts against the joint runs before calling make_figure().
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Rectangle
from matplotlib.text import Text


OUTPUT = Path(__file__).resolve().with_name("taper_effect_vertical_en_spokenwoz")
ATTACKS = ("ADDUCE", "CoT", "CoT_N")
ATTACK_LABELS = tuple("Ours" if name == "ADDUCE" else name for name in ATTACKS)
ATTACK_MODELS = {"DailyDialog": "DS", "SynthDialog": "DS", "SpokenWOZ": "Qwen"}
# Each row contains V1, V2 and V3. Each tuple follows the order in ATTACKS.
# Row keys identify the defense model. Counts come from privacy_index.json,
# methods.{no-defense,x-defense}.independent_by_tier in the joint runs.
DATA = {
    "DailyDialog": {
        "none":     ((184, 91, 337), (105, 80, 142), (6, 3, 13)),
        "DeepSeek": ((56, 52, 161), (2, 8, 22), (0, 0, 1)),
        "Qwen":     ((83, 57, 184), (5, 9, 18), (3, 1, 1)),
    },
    "SynthDialog": {
        "none":     ((690, 280, 804), (150, 85, 186), (45, 27, 51)),
        "DeepSeek": ((231, 155, 624), (11, 12, 29), (3, 4, 11)),
    },
    "SpokenWOZ": {
        "none":     ((247, 111, 487), (19, 13, 30), (59, 12, 62)),
        "DeepSeek": ((202, 78, 413), (0, 0, 10), (1, 0, 1)),
    },
}
# Each model uses the same V1, V2, V3 shades in both panels, followed by its text color.
SERIES = {
    "none":     (("#F2B6A9", "#DE7D6E", "#A23F38"), "#9D4136"),
    "DeepSeek": (("#91AFCE", "#365781", "#142E4F"), "#26476F"),
    "Qwen":     (("#A9DCD1", "#5DB2A5", "#17665D"), "#17665D"),
}
INK, AXIS, RULE = "#222B34", "black", "#8CA3B5"
FONTS = {f.name for f in fontManager.ttflist}
FONT = next((f for f in ("Arial", "Liberation Sans") if f in FONTS), "DejaVu Sans")

# The 276 pt canvas prints at 158.9 pt in the ICML paper, giving 9.5 pt
# labels and 9.9 pt dataset titles. The bar annotations stay at 9.3 pt here.
WIDTH, HEIGHT = 460, 276
LEFT, RIGHT, PANEL_HEIGHT = 39, WIDTH - 9, 86
LABEL_SIZE, TITLE_SIZE = 16.5, 17.2
# Both panels print at the same height. Match the 9.5 pt ticks on 5(a)'s 166 pt canvas.
Y_TICK_SIZE = 9.5 * HEIGHT / 166


def bar_layout():
    """Fit equal-width bars in the original panel, with all gaps in points."""
    # CoT_N needs extra space in the two-bar groups. The three-bar groups
    # already have wider centers, so reduce the gap after DailyDialog.
    left_margin, right_margin = 6, 2
    method_gaps = (4, 10)
    dataset_gaps = {"DailyDialog": 0, "SynthDialog": 10, "SpokenWOZ": 18}
    n = len(ATTACKS)
    gaps = left_margin + right_margin + sum(dataset_gaps.values()) + len(DATA) * sum(method_gaps)
    bar_width = (RIGHT - LEFT - gaps) / (n * sum(map(len, DATA.values())))
    centers, dividers = {}, []
    x = left_margin
    for dataset, rows in DATA.items():
        dataset_gap = dataset_gaps[dataset]
        if dataset_gap:
            dividers.append(x + dataset_gap / 2)
            x += dataset_gap
        group_width = len(rows) * bar_width
        centers[dataset] = tuple(x + (i + .5) * group_width + sum(method_gaps[:i]) for i in range(n))
        x += n * group_width + sum(method_gaps)
    return centers, dividers, bar_width


CENTERS, DIVIDERS, BAR_WIDTH = bar_layout()


class TierSwatch(HandlerBase):
    """Show each model's V1, V2 and V3 shades from bottom to top."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        band = height / len(orig_handle)
        return [
            Rectangle((-xdescent, i * band - ydescent), width, band,
                      facecolor=color, edgecolor="none", linewidth=0, transform=trans)
            for i, color in enumerate(orig_handle)
        ]


def draw_panel(fig, top, label, first_tier, yticks, show_attacks):
    """Stack the selected tiers and label every column, including zero totals."""
    ax = fig.add_axes([LEFT / WIDTH, 1 - (top + PANEL_HEIGHT) / HEIGHT,
                       (RIGHT - LEFT) / WIDTH, PANEL_HEIGHT / HEIGHT])
    peak = 0
    start = first_tier - 1
    for dataset, centers in CENTERS.items():
        rows = DATA[dataset]
        for j, (model, tiers) in enumerate(rows.items()):
            shades, ink = SERIES[model]
            position = j - (len(rows) - 1) / 2
            xs = [x + position * BAR_WIDTH for x in centers]
            totals = [0] * len(xs)
            for k in range(start, len(tiers)):
                ax.bar(xs, tiers[k], width=BAR_WIDTH, bottom=totals,
                       color=shades[k], edgecolor="none", linewidth=0)
                totals = [base + value for base, value in zip(totals, tiers[k])]
            peak = max(peak, *totals)
            for x, count in zip(xs, totals):
                # Slightly separate adjacent three-digit totals such as 184 and 203.
                ax.annotate(f"{count:,}", (x, count), xytext=(1.25 * position, 1.7), textcoords="offset points",
                            ha="center", va="bottom", color=ink, fontsize=9.3)

    ax.set_xlim(0, RIGHT - LEFT)
    ax.set_ylim(0, peak * PANEL_HEIGHT / (PANEL_HEIGHT - 13))
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter("{x:.0f}")
    ax.set_xticks([x for xs in CENTERS.values() for x in xs], ATTACK_LABELS * len(CENTERS))
    ax.tick_params(axis="x", colors=INK, labelsize=LABEL_SIZE, length=0, pad=3, labelbottom=show_attacks)
    ax.tick_params(axis="y", colors=AXIS, labelsize=Y_TICK_SIZE, length=3, width=.9, pad=2.4)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_stretch("condensed")
    for tick in ax.get_yticklabels():
        tick.set_weight("normal")
    ax.grid(False, which="both", axis="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.spines[["left", "bottom"]].set_linewidth(1)
    for divider in DIVIDERS:
        ax.axvline(divider, color=RULE, lw=.8, ls=(0, (3, 3)))
    ax.text(.012, .86, label, transform=ax.transAxes, ha="left", va="center", fontsize=LABEL_SIZE, color=AXIS)


def make_figure():
    """Return the overview without changing the importing program's font settings."""
    with plt.rc_context({"font.family": FONT, "font.weight": "bold", "text.color": INK}):
        fig = _draw_figure()
    # Matplotlib's bundled font is wider than Arial and Liberation Sans.
    if FONT == "DejaVu Sans":
        for text in fig.findobj(Text):
            text.set_fontsize(text.get_fontsize() * .82)
    return fig


def _draw_figure():
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=144, facecolor="white")
    for dataset, xs in CENTERS.items():
        x = (LEFT + (xs[0] + xs[-1]) / 2) / WIDTH
        fig.text(x, 1 - 11 / HEIGHT, dataset, ha="center", va="center", fontsize=TITLE_SIZE)
        fig.text(x, 1 - 29 / HEIGHT, f"({ATTACK_MODELS[dataset]})",
                 ha="center", va="center", fontsize=LABEL_SIZE, weight="normal")

    draw_panel(fig, top=39, label="V1 + V2 + V3", first_tier=1, yticks=(0, 500, 1000), show_attacks=False)
    draw_panel(fig, top=39 + PANEL_HEIGHT + 16, label="V2 + V3", first_tier=2,
               yticks=(0, 120, 240), show_attacks=True)
    fig.legend(
        handles=[shades for shades, _ in SERIES.values()],
        labels=["No defense" if model == "none" else f"TAPER ({model})" for model in SERIES],
        handler_map={tuple: TierSwatch()}, ncol=len(SERIES), loc="center",
        bbox_to_anchor=(.5, 12 / HEIGHT), prop={"weight": "bold", "size": LABEL_SIZE, "stretch": "condensed"},
        handlelength=1.1, handleheight=.93, handletextpad=.35, columnspacing=1.25,
        borderaxespad=0, borderpad=0, frameon=False,
    )
    return fig


if __name__ == "__main__":
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "taper-effect-en"}):
        figure = make_figure()
        for ext, metadata in ((".png", {}), (".pdf", {"CreationDate": None}), (".svg", {"Date": None})):
            path = OUTPUT.with_suffix(ext)
            figure.savefig(path, dpi=360, metadata=metadata)
            print(path.name)
        plt.close(figure)
