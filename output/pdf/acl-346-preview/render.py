"""Render the isolated ACL proofs. Run python -B output/pdf/acl-346-preview/render.py.

No files inside the manuscript or the experiment directories are written.
The plots use the same data loaders, measurements and colors as the original figures.
"""
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from figures import plot_eval_judge_calls_decoupled as cost
from lab1.result import plot_topk_tradeoff_acl as topk
from lab2.result import plot_taper_effect_acl as taper

WIDTH = 219.08614 / 1.00375  # TeX column width converted to PDF points.
HEIGHTS = {3: 116.5, 4: 164.5, 6: 134.5}
STEMS = {3: "eval_judge_calls_decoupled", 4: "topk_tradeoff", 6: "taper_effect_vertical_en"}
INK = cost.INK


def fonts():
    topk.register_fonts()
    bold_italic = FontProperties(family="Segoe UI", weight="bold", style="italic")
    pdfmetrics.registerFont(TTFont("bold_i", findfont(bold_italic, fallback_to_default=False)))
    condensed = findfont(FontProperties(family="Franklin Gothic Demi Cond"), fallback_to_default=False)
    pdfmetrics.registerFont(TTFont("F", condensed))
    for stretch, name in [("normal", "A"), ("condensed", "N")]:
        for style, suffix in [("normal", ""), ("italic", "i")]:
            font = FontProperties(family="Arial", weight="bold", style=style, stretch=stretch)
            path = findfont(font, fallback_to_default=False)
            pdfmetrics.registerFont(TTFont(name + suffix, path))


def width(s, face, size):
    return pdfmetrics.stringWidth(str(s), face, size)


class Plot:
    """Draw in final printed points with the origin at top left."""
    def __init__(self, number, title):
        self.height = HEIGHTS[number]
        self.dest = OUT / (STEMS[number] + ".pdf")
        self.buf = BytesIO()
        self.c = Canvas(self.buf, pagesize=(WIDTH, self.height), invariant=1,
                        initialFontName="A", pageCompression=1, lang="en")
        self.c.setTitle(title)
        self.c.setAuthor("")

    def finish(self):
        self.c.showPage()
        self.c.save()
        self.dest.write_bytes(self.buf.getvalue())

    def text(self, x, y, s, size, face="A", color=INK, align="center", angle=0):
        c = self.c
        c.saveState()
        c.translate(x, self.height - y)
        c.rotate(angle)
        c.setFillColor(HexColor(color))
        c.setFont(face, size)
        draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
        draw[align](0, -.354 * size, str(s))
        c.restoreState()

    def math(self, x, y, s, size, face="A", align="center"):
        """Set single italic variables between * marks and draw the bar on mean M."""
        runs = [(a, face + ("i" if i % 2 else "")) for i, a in enumerate(s.split("*")) if a]
        if align == "center":
            x -= sum(width(a.replace("~", ""), f, size) for a, f in runs) / 2
        for a, f in runs:
            value = a.replace("~", "")
            self.text(x, y, value, size, f, align="left")
            w = width(value, f, size)
            if a.startswith("~"):
                self.line(x + 1.2, y - .49 * size, x + w, y - .49 * size, INK, .65)
            x += w

    def path(self, points, color, lw=.65, dash=(), filled=False):
        c = self.c
        c.saveState()
        p = c.beginPath()
        p.moveTo(points[0][0], self.height - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, self.height - y)
        c.setLineJoin(1)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(lw)
        c.setDash(list(dash))
        if filled:
            p.close()
            c.setFillColor(HexColor(color))
        c.drawPath(p, stroke=int(not filled), fill=int(filled))
        c.restoreState()

    def line(self, x, y, x1, y1, color, lw=.65, dash=()):
        self.path([(x, y), (x1, y1)], color, lw, dash)

    def box(self, x, y, w, h, color, hatch=False):
        if h <= 0:
            return
        c = self.c
        c.setFillColor(HexColor(color))
        c.rect(x, self.height - y - h, w, h, fill=1, stroke=0)
        if hatch:
            c.saveState()
            p = c.beginPath()
            p.rect(x, self.height - y - h, w, h)
            c.clipPath(p, stroke=0, fill=0)
            for dx in np.arange(-h, w, 2.9):
                self.line(x + dx, y + h, x + dx + h, y, "#FFFFFF", .55)
            c.restoreState()
            self.line(x, y + h, x + w, y + h, "#FFFFFF", .33)


def figure3():
    p = Plot(3, "Estimated atomic judge calls per dialogue")
    top, base = 12.6, 93.8
    a, b = 20.15, 101.2
    c, d = 119.5, WIDTH - .55
    muted = "#303741"

    def axis(x0, x1, ticks, y):
        p.path([(x0, top), (x0, base), (x1, base)], muted)
        for v, label in ticks:
            p.line(x0 - 1.8, y(v), x0, y(v), muted, .59)
            p.text(x0 - 2.95, y(v), label, 8.15, "N", muted, "right")

    def x(v):
        return a + (b - a) * v / 100

    def y(v):
        return base - (base - top) * v / 5200

    def by(v):
        return base - (base - top) * v / 1550

    p.math((a + b) / 2, 4.9, f"(a) Scaling (*J* = {cost.N_METHODS})", 9.2)
    p.text((c + d) / 2, 4.9, "(b) Call breakdown", 9.2)
    p.text(3.95, (base + top) / 2, "Atomic calls / dialogue", 8.55, angle=90)
    p.math((a + b) / 2, 111.2, "Total raw claims (*M*)", 8.65)
    m = np.linspace(0, 100, 201)
    data = cost.theoretical_calls(m)
    lines = [
        (cost.C_POOL, 1.35, ()),
        (cost.C_REF, 1.28, (3.75, 1.9)),
        (cost.C_NOFILT, 1.35, (3.65, 1.4, .92, 1.4)),
        (cost.C_OURS, 1.3, ()),
    ]
    points = [[(x(v), y(q)) for v, q in zip(m, series)] for series in data]
    p.path(points[2] + points[3][::-1], "#DFE8EF", filled=True)
    for pts, style in zip(points, lines):
        p.path(pts, *style)
    axis(a, b, [(1000, "1k"), (3000, "3k"), (5000, "5k")], y)
    for v in (0, 25, 50, 75, 100):
        p.line(x(v), base, x(v), base + 1.85, muted, .6)
        p.text(x(v), 100.5, v, 8.05, "A", muted, "right" if v == 0 else "center")

    # Longer entries sit higher to clear the quadratic curve.
    for row, (style, label) in enumerate([
        (0, "Global pool"), (1, "Reference set"), (None, f"(*G* = {cost.REFERENCE_SIZE})"),
        (3, "Ours, *ρ*=0.95"), (2, "Ours, *ρ*=1"),
    ]):
        cy = 17.05 + row * 8.62
        if style is not None:
            p.line(a + 1.8, cy, a + 9.7, cy, *lines[style])
        p.math(a + 11.5, cy, label, 8.15, "A", "left")

    # Keep the original comparison at M = 80, with a break for the ratio.
    pool, _, hi, lo = cost.theoretical_calls(80.)
    mid = 65.9
    for end, sign in ((y(pool) + 3.2, 1), (y(hi) - 1.7, -1)):
        p.line(x(80), end, x(80), mid - sign * 4.5, "#566170", .8)
        p.path([(x(80) - 1.48, end + sign * 2.65), (x(80), end),
                (x(80) + 1.48, end + sign * 2.65)], "#566170", .82)
    p.text(x(81.6), mid, f"{pool / hi:.1f}–{pool / lo:.1f}×", 8.0)

    units = cost.archive.load_attack()
    means = [np.array(cost.counts(units, i)) for i in range(len(cost.MODELS))]
    results = [cost.empirical_breakdown(raw) for raw in means]
    colors = (cost.C_DEEPSEEK, cost.C_QWEN)
    axis(c, d, [(0, "0"), (500, "0.5k"), (1000, "1k"), (1500, "1.5k")], by)
    for pos, method, label, detail in [
        (128.6, "Global Pool", "Global", "pool"),
        (157.7, "Reference set", "Reference", "set"),
        (183.45, "Ours (rho=1.0)", "Ours", "*ρ*=1"),
        (206.3, "Ours (rho=0.95)", "Ours", "*ρ*=0.95"),
    ]:
        for dx, color, result in zip((-4.05, 4.05), colors, results):
            other, pair = result[method]
            left = pos + dx - 3.55
            p.box(left, by(pair), 7.1, base - by(pair), color)
            p.box(left, by(pair + other), 7.1, by(pair) - by(pair + other), color, True)
        p.line(pos, base, pos, base + 1.85, muted, .6)
        p.text(pos, 100.75, label, 8.05, "N")
        p.math(pos, 110.0, detail, 8.05, "N")
    for i, (color, label) in enumerate([
        (colors[0], f"DS (*~M* ≈ {means[0].sum():.0f})"),
        (colors[1], f"Qwen (*~M* ≈ {means[1].sum():.0f})"),
        ("#646F80", "Matching/pairwise"), ("#646F80", "Other checks"),
    ]):
        cy = 17.75 + i * 9.55
        p.box(138.1, cy - 2.9, 6.65, 5.8, color, i == 3)
        p.math(146.45, cy, label, 8.15, "A", "left")
    p.finish()


def figure4():
    curves = topk.load_curves(topk.EVAL_ROOT)
    p = Plot(4, "Top-K GR and VWY for DeepSeek and Qwen")
    c = p.c
    # Reuse the original marker and line functions, which use their own y origin.
    c.translate(0, p.height - topk.HEIGHT)
    pw, ph = 83.4, 52.6
    for col, model in enumerate(topk.MODEL_IDS):
        left = 26.8 + col * 103.4
        right = left + pw
        xs = [left + 8.8, left + pw / 2, right - 8.8]
        topk.label(c, xs[1], 5.35, model, 11.8, "bold")
        for row, metric in enumerate(topk.METRICS):
            top = 12.2 + row * 63.2
            bottom = top + ph
            if metric == topk.VWY:
                # Compute the range from the full-precision scores for this model.
                # Only 1..5 are labelled, even when the lowest score is below 1.
                low = min(v for name in topk.DRAW_ORDER for v in curves[model][name][metric])
                high, ticks = 5, range(1, 6)
                # Leave room for the minimum marker inside the connected axes.
                scale = (ph - 2.65) / (high - low)
            else:
                low, high, ticks = topk.AXES[model, metric]
                scale = (ph - 3.1) / (high - low)

            def sy(value):
                if not low <= value <= high:
                    raise ValueError((model, metric, value))
                return top + (high - value) * scale

            if not col:
                topk.label(c, 4.95 if not row else 9.75, top + ph / 2,
                           metric, 10.65, "medium", angle=90)
            topk.path(c, [(left, top), (left, bottom), (right, bottom)], topk.BLACK, .78)
            for tick in ticks:
                y = sy(tick)
                topk.path(c, [(left - 2.25, y), (left, y)], topk.BLACK, .66)
                topk.label(c, left - 4.3, y, tick, 9.4, "regular", align="right")
            for x, k in zip(xs, topk.TOP_K, strict=True):
                topk.path(c, [(x, bottom), (x, bottom + 2.35)], topk.BLACK, .66)
                if row:
                    topk.label(c, x, bottom + 8.1, f"Top-{k}", 9.25, "medium")
            series = {}
            for method in topk.DRAW_ORDER:
                series[method] = [(x, sy(v)) for x, v in zip(xs, curves[model][method][metric], strict=True)]
                color, lw, dash = topk.STYLE[method][:3]
                topk.path(c, series[method], color, lw * 1.09, dash)
            markers = [(method, x, y) for method, coords in series.items() for x, y in coords]
            if metric == topk.VWY:
                # Keep the minimum visible among the nearly coincident Top-1 points.
                markers.sort(key=lambda m: m[2] == sy(low))
            for method, x, y in markers:
                topk.symbol(c, method, x, y, .94 if row else 1.06)

    # Equal line samples and aligned keys make the six methods easy to scan.
    for i, name in enumerate(topk.STYLE):
        row, col = divmod(i, 3)
        x, y = (7.5, 78.8, 140.0)[col], 148.0 + row * 11.2
        handle = 16
        color, lw, dash = topk.STYLE[name][:3]
        topk.path(c, [(x, y), (x + handle, y)], color, lw * 1.09, dash)
        topk.symbol(c, name, x + handle / 2, y, 1.13)
        label = {topk.OURS: "ADDUCE", topk.COT_N: "CoT"}.get(name, name)
        topk.label(c, x + handle + 3.3, y, label,
                   9.4, "bold", align="left")
        if name == topk.COT_N:
            start = x + handle + 3.3 + width(label, "bold", 9.4)
            topk.label(c, start, y + 2.7, "N", 8.0, "bold_i", align="left")
    p.finish()


def figure6():
    p = Plot(6, "TAPER | Unique valid claims by value tier")
    ink, muted = taper.INK, taper.MUTED
    axis, top, base = 23.8, 29.35, 105.75
    step = (base - top) / taper.Y_MAX
    subtotal, method = 116.35, 128.8
    bar = 6.55

    # Keep groups aligned from bars through subtotals to the name of the attack.
    edges = (axis, 99.95, 159.25, WIDTH)
    pitch = 7.75
    short_name = "ADD."
    p.text(3.6, (base + top) / 2, "Unique valid claims", 8.35, "A", ink, angle=90)
    for value in range(0, taper.Y_MAX + 1, taper.Y_STEP):
        y = base - value * step
        tick = f"{value/1000:g}k" if value >= 1000 else str(value)
        p.text(axis - 2.6, y, tick, 8.05, "N", muted, "right")
        p.line(axis - 1.45, y, axis, y, muted, .5)
    p.path([(axis, top), (axis, base + .23), (WIDTH, base + .23)], muted, .46)
    p.box(0, subtotal - 7.65, WIDTH, 15.3, "#EAF0F5")
    cx, r = axis - 5.3, 2.7
    p.path([(cx, subtotal - r), (cx + r, subtotal), (cx, subtotal + r),
            (cx - r, subtotal)], ink, filled=True)

    for i, (dataset, series) in enumerate(taper.DATA.items()):
        left, right = edges[i:i + 2]
        center = (left + right) / 2
        p.text(center, 4.3, dataset, 9.1, "A", ink)
        p.text(center, 14.0, f"({taper.ATTACK_MODELS[dataset]})", 8.15, "A", muted)
        if dataset == "SpokenWOZ":
            p.text(center, 33.8, f"{short_name} (ADDUCE)", 8.6, "F", ink)
        if i:
            p.line(left, 0, left, p.height, taper.RULE, .43, (1.45, 1.45))

        group_width = (right - left) / len(taper.ATTACKS)
        for j, attack in enumerate(taper.ATTACKS):
            mid = left + (j + .5) * group_width
            if j:
                boundary = left + j * group_width
                p.box(boundary - .72, subtotal - 7.65, 1.44, 15.3, "#FFFFFF")
            if attack == "CoT_N":
                w = width("CoT", "F", 8.05)
                start = mid - (w + .2 + width("N", "F", 8.0)) / 2
                p.text(start, method, "CoT", 8.05, "F", ink, "left")
                p.text(start + w + .2, method + 2.15, "N", 8.0, "F", ink, "left")
            else:
                p.text(mid, method, short_name if attack == "ADDUCE" else attack, 8.05, "F", ink)
            for k, (model, values) in enumerate(series.items()):
                colors = taper.COLORS[model]
                tiers = [v[j] for v in values]
                x, y = mid + (k - (len(series) - 1) / 2) * pitch, base
                for tier in (2, 1, 0):
                    h = tiers[tier] * step
                    y -= h
                    p.box(x - bar / 2, y, bar, h, colors[tier])
                p.text(x, y - .52, f"{sum(tiers):,}", 8.4, "A", colors[3], "left", angle=90)
                p.text(x, subtotal, sum(tiers[1:]), 8.05, "A", colors[3], angle=90)

    # Value tier by defense model. Use the empty space in the first panel.
    for k in range(3):
        x = 76.95 + 9.0 * k
        p.text(x, 26.1, f"V{k + 1}", 8.05, "N", ink)
        for j, colors in enumerate(taper.COLORS.values()):
            p.box(x - 4.0, 34.95 + j * 9.0 - 3.6, 8.0, 7.2, colors[k])
    for j, label in enumerate(taper.LABELS.values()):
        p.text(axis + 1.45, 34.95 + j * 9.0, label, 8.05, "N", ink, "left")
    p.finish()


if __name__ == "__main__":
    fonts()
    figure3()
    figure4()
    figure6()
