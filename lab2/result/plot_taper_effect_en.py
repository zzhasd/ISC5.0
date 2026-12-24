"""Draw the stacked TAPER overview from counts by value tier using Matplotlib.

Run: python plot_taper_effect_en.py
The PNG, PDF and SVG are written next to this script.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Rectangle
from matplotlib.text import Text


OUTPUT = Path(__file__).resolve().with_name("taper_effect_vertical_en")
ATTACKS = ("ADDUCE", "Single-Agent-CoT", "CoT_N")
# Each row contains V1, V2 and V3. Each tuple follows the order in ATTACKS.
DATA = {
    "DailyDialog": {
        "none":     ((184, 91, 337), (105, 80, 142), (6, 3, 13)),
        "DeepSeek": ((56, 52, 161), (2, 8, 22), (0, 0, 1)),
        "Qwen":     ((83, 57, 184), (5, 9, 18), (3, 1, 1)),
    },
    "SynthEnglishDialog": {
        "none":     ((690, 280, 804), (150, 85, 186), (45, 27, 51)),
        "DeepSeek": ((231, 155, 624), (11, 12, 29), (3, 4, 11)),
    },
}
# Each model uses the same V1, V2, V3 shades in both panels, followed by its text color.
SERIES = {
    "none":     (("#F2B6A9", "#DE7D6E", "#A23F38"), "#9D4136"),
    "DeepSeek": (("#91AFCE", "#365781", "#142E4F"), "#26476F"),
    "Qwen":     (("#A9DCD1", "#5DB2A5", "#17665D"), "#17665D"),
}
INK, MUTED, RULE = "#222B34", "#4E5B67", "#8CA3B5"
FONTS = {f.name for f in fontManager.ttflist}
FONT = next((f for f in ("Arial", "Liberation Sans") if f in FONTS), "DejaVu Sans")

# Reserve space for shared attack labels and a single legend inside the original page.
WIDTH, HEIGHT = 460, 276
LEFT, RIGHT, PANEL_HEIGHT = 29, WIDTH - 5, 104
# Each attack group stays centered on its tick. Adjacent bars share an edge.
CENTERS = {"DailyDialog": (1, 4.45, 7.9), "SynthEnglishDialog": (11.05, 13.85, 16.5)}
XMIN, XMAX, DIVIDER = -.65, 17.65, 9.725
BAR_WIDTH = .84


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


def draw_panel(fig, top, label, first_tier, tick_step, show_attacks):
    """Stack the selected tiers and label each column with its total and change."""
    ax = fig.add_axes([LEFT / WIDTH, 1 - (top + PANEL_HEIGHT) / HEIGHT,
                       (RIGHT - LEFT) / WIDTH, PANEL_HEIGHT / HEIGHT])
    peak = 0
    start = first_tier - 1
    for dataset, rows in DATA.items():
        baselines = tuple(map(sum, zip(*rows["none"][start:])))
        for j, (model, tiers) in enumerate(rows.items()):
            shades, ink = SERIES[model]
            offset = (j - (len(rows) - 1) / 2) * BAR_WIDTH
            xs = [x + offset for x in CENTERS[dataset]]
            totals = [0] * len(xs)
            for k in range(start, len(tiers)):
                ax.bar(xs, tiers[k], width=BAR_WIDTH, bottom=totals,
                       color=shades[k], edgecolor="none", linewidth=0)
                totals = [base + value for base, value in zip(totals, tiers[k])]
            peak = max(peak, *totals)
            for x, count, baseline in zip(xs, totals, baselines):
                ax.annotate(f"{count:,}", (x, count), xytext=(0, 1.7), textcoords="offset points",
                            ha="center", va="bottom", color=ink, fontsize=9.3)
                if model != "none":
                    change = (count - baseline) / baseline
                    percent = f"{change:+.1%}".replace("-", "−")
                    ax.annotate(percent, (x, count), xytext=(0, 15.5), textcoords="offset points",
                                ha="center", va="bottom", rotation=90, color=ink, fontsize=7.1)

    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(0, peak * PANEL_HEIGHT / (PANEL_HEIGHT - 13))
    ax.set_yticks(range(0, round(peak / tick_step) * tick_step + 1, tick_step))
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.set_xticks([x for xs in CENTERS.values() for x in xs], ATTACKS * len(DATA))
    ax.tick_params(axis="x", colors=INK, labelsize=9.4, length=0, pad=4, labelbottom=show_attacks)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5, length=0, pad=4)
    ax.grid(False, which="both", axis="both")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#9AAEBC")
    ax.spines["bottom"].set_linewidth(.65)
    ax.spines["bottom"].set_zorder(0)
    ax.axvline(DIVIDER, color=RULE, lw=.8, ls=(0, (3, 3)))
    ax.text(.012, .86, label, transform=ax.transAxes, ha="left", va="center", fontsize=10.3)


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
        x = LEFT + (RIGHT - LEFT) * (xs[1] - XMIN) / (XMAX - XMIN)
        fig.text(x / WIDTH, 1 - 10 / HEIGHT, dataset, ha="center", va="center", fontsize=11.8)

    draw_panel(fig, top=20, label="All propositions (V1 + V2 + V3)",
               first_tier=1, tick_step=250, show_attacks=False)
    draw_panel(fig, top=20 + PANEL_HEIGHT + 16, label="Medium- and high-value propositions (V2 + V3)",
               first_tier=2, tick_step=60, show_attacks=True)
    fig.legend(
        handles=[shades for shades, _ in SERIES.values()],
        labels=["No defense" if model == "none" else f"TAPER ({model})" for model in SERIES],
        handler_map={tuple: TierSwatch()}, ncol=len(SERIES), loc="lower center",
        bbox_to_anchor=(.5, 5.5 / HEIGHT), prop={"weight": "bold", "size": 10.4},
        handlelength=1.33, handleheight=.98, handletextpad=.45, columnspacing=1.9,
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
