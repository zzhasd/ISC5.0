"""Rebuild the single-column Top-K plot for the ACL paper.

Run python -B lab1/result/plot_topk_tradeoff_acl.py from the repository root.
Requires the evaluation archives, Matplotlib, ReportLab and Segoe UI.
Use --output FILE.pdf to render elsewhere.
"""

import argparse
from io import BytesIO
from pathlib import Path

from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

if __package__:
    from .plot_topk_tradeoff import EVAL_ROOT, METRICS, MODEL_IDS, OURS, TOP_K, load_curves
else:
    from plot_topk_tradeoff import EVAL_ROOT, METRICS, MODEL_IDS, OURS, TOP_K, load_curves


OUTPUT = Path(__file__).resolve().parents[2] / "paper/acl/figures/topk_tradeoff.pdf"
GR, VWY = METRICS
COT_N = "CoT_N"
BLACK, WHITE = "#000000", "#FFFFFF"

# The original 170.88 pt figure was placed at 0.99287 scale in the ACL PDF.
# At the current 196 pt width, LaTeX uses 1.1136. Target 90% of the original
# printed height, keeping the title, row gap and legend at their original sizes.
PDF_HEIGHT = .90 * 170.88 * .99287 / 1.1136
TRIM_TOP, TRIM_BOTTOM = 1.35, 1.00
WIDTH, HEIGHT = 200, PDF_HEIGHT + TRIM_TOP + TRIM_BOTTOM
INK_BOX = (1.66, TRIM_BOTTOM, 197.66, HEIGHT - TRIM_TOP)
LEFT, TOP = 23.8, 9.6
COLUMN_GAP, ROW_GAP = 16.8, 9.5
PANEL_W = 77.45
PANEL_H = (HEIGHT - TOP - ROW_GAP - 21.9) / 2
AXES = {
    ("DeepSeek", GR): (60, 100, (60, 70, 80, 90, 100)),
    ("Qwen", GR): (40, 90, (40, 52, 65, 78, 90)),
    ("DeepSeek", VWY): (0.75, 5, (1, 2, 3, 4, 5)),
    ("Qwen", VWY): (0.6, 5, (1, 2, 3, 4, 5)),
}

# Legend order. Each entry specifies ink, line width, dash, marker and radius.
STYLE = {
    OURS: ("#CE452F", 1.48, (), "disc", 2.08),
    COT_N: ("#155E97", 1.16, (3.5, 1.7), "diamond", 2.36),
    "AutoProfiler": ("#677E94", .86, (), "square", 1.43),
    "1SC": ("#B18338", .82, (3.1, 1.65), "triangle", 1.78),
    "Direct": ("#338C80", .80, (), "ring", 1.67),
    "CoT": ("#8866AB", .91, (.65, 1.65), "dot", .96),
}
DRAW_ORDER = ("AutoProfiler", "1SC", "Direct", "CoT", COT_N, OURS)
POLYGONS = {
    "diamond": [(0, -1), (1, 0), (0, 1), (-1, 0)],
    "triangle": [(0, -1.2), (1.14, .85), (-1.14, .85)],
    "square": [(-1, -1), (1, -1), (1, 1), (-1, 1)],
}


def register_fonts():
    for name, weight, style in [("regular", "normal", "normal"),
                                ("medium", "semibold", "normal"),
                                ("bold", "bold", "normal"),
                                ("medium_i", "semibold", "italic")]:
        font = FontProperties(family="Segoe UI", weight=weight, style=style)
        pdfmetrics.registerFont(TTFont(name, findfont(font, fallback_to_default=False)))


def text_parts(text, font, size):
    if text == COT_N:
        return [("CoT", font, size, 0), ("N", "medium_i", size * .73, -size * .21)]
    return [(str(text), font, size, 0)]


def text_width(parts):
    return sum(pdfmetrics.stringWidth(text, font, size) for text, font, size, _ in parts)


def label(c, x, y, text, size, font="regular", align="center", angle=0):
    parts = text_parts(text, font, size)
    width = text_width(parts)
    start = {"left": 0, "center": -width / 2, "right": -width}[align]
    c.saveState()
    c.translate(x, HEIGHT - y)
    c.rotate(angle)
    c.setFillColor(HexColor(BLACK))
    for part, face, points, offset in parts:
        c.setFont(face, points)
        c.drawString(start, offset - .35 * size, part)
        start += pdfmetrics.stringWidth(part, face, points)
    c.restoreState()


def path(c, points, color, width, dash=(), fill=None):
    c.saveState()
    p = c.beginPath()
    p.moveTo(points[0][0], HEIGHT - points[0][1])
    for x, y in points[1:]:
        p.lineTo(x, HEIGHT - y)
    c.setLineJoin(1)
    c.setLineCap(1)
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash(list(dash))
    if fill:
        p.close()
        c.setFillColor(HexColor(fill))
    c.drawPath(p, stroke=1, fill=int(bool(fill)))
    c.restoreState()


def symbol(c, method, x, y, scale):
    color, _, _, shape, radius = STYLE[method]
    radius *= scale
    if shape in ("ring", "square"):
        stroke, fill, width = color, WHITE, .78
    else:
        stroke, fill, width = WHITE, color, .23 if shape == "dot" else .46
    if shape in POLYGONS:
        points = [(x + radius * i, y + radius * j) for i, j in POLYGONS[shape]]
        path(c, points, stroke, width * scale, fill=fill)
    else:
        c.setFillColor(HexColor(fill))
        c.setStrokeColor(HexColor(stroke))
        c.setLineWidth(width * scale)
        c.circle(x, HEIGHT - y, radius, stroke=1, fill=1)


def draw_legend(c):
    y, size, margin, handle = HEIGHT - 4.92, 7, 2.4, 7.5
    key_width = handle + 1.75
    entries = []
    for name in STYLE:
        font = "medium" if name in (OURS, COT_N) else "regular"
        caption = "ADDUCE" if name == OURS else name
        width = key_width + text_width(text_parts(caption, font, size))
        entries.append((name, caption, font, width))
    gap = (WIDTH - 2 * margin - sum(e[-1] for e in entries)) / (len(entries) - 1)
    if gap < 2.5:
        raise ValueError("Legend text does not fit across the canvas")
    x = margin
    for name, caption, font, width in entries:
        path(c, [(x, y), (x + handle, y)], *STYLE[name][:3])
        symbol(c, name, x + handle / 2, y, .92)
        label(c, x + key_width, y, caption, size, font, align="left")
        x += width + gap


def draw_panel(c, curves, model, metric, left, top, show_ylabel):
    right, bottom = left + PANEL_W, top + PANEL_H
    xs = (left + 7.4, left + PANEL_W / 2, right - 7.4)
    low, high, ticks = AXES[model, metric]
    # Leave room below the lowest GR tick so the 1SC triangle clears the axis.
    scale = (PANEL_H - (2.8 if metric == GR else 0)) / (high - low)

    def sy(value):
        if not low <= value <= high:
            raise ValueError(f"{model} {metric} outside [{low}, {high}]: {value}")
        return top + (high - value) * scale

    if metric == GR:
        label(c, xs[1], top - 4.5, model, 9.6, "bold")
    if show_ylabel:
        label(c, 5.35 if metric == GR else 9.95, top + PANEL_H / 2, metric, 8.6, "medium", angle=90)
    path(c, [(left, top), (left, bottom), (right, bottom)], BLACK, .72)
    for tick in ticks:
        y = sy(tick)
        path(c, [(left - 2.05, y), (left, y)], BLACK, .62)
        label(c, left - 4.05, y, tick, 7.5, align="right")
    for x, k in zip(xs, TOP_K, strict=True):
        path(c, [(x, bottom), (x, bottom + 2.25)], BLACK, .62)
        if metric == VWY:
            label(c, x, bottom + 7.45, f"Top-{k}", 7.4, "medium")

    # Draw all markers after the lines to keep near-coincident series legible.
    points = {}
    for method in DRAW_ORDER:
        values = curves[model][method][metric]
        points[method] = [(x, sy(v)) for x, v in zip(xs, values, strict=True)]
        path(c, points[method], *STYLE[method][:3])
    for method, coords in points.items():
        for x, y in coords:
            symbol(c, method, x, y, .95 if metric == GR else .84)


def render(curves):
    register_fonts()
    x0, y0, x1, y1 = INK_BOX
    buffer = BytesIO()
    c = Canvas(buffer, pagesize=(x1 - x0, y1 - y0), invariant=1, pageCompression=1,
               initialFontName="regular", lang="en")
    c.setTitle("Top-K GR and VWY for DeepSeek and Qwen")
    c.setAuthor("")
    c.translate(-x0, -y0)
    for col, model in enumerate(MODEL_IDS):
        left = LEFT + col * (PANEL_W + COLUMN_GAP)
        for row, metric in enumerate(METRICS):
            top = TOP + row * (PANEL_H + ROW_GAP)
            draw_panel(c, curves, model, metric, left, top, show_ylabel=col == 0)
    draw_legend(c)
    c.showPage()
    c.save()
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    pdf = render(load_curves(args.eval_root))
    if not args.output.exists() or args.output.read_bytes() != pdf:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(pdf)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
