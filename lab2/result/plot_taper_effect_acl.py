"""Build the single-panel TAPER figure used in paper/acl/main.tex.

Run python lab2/result/plot_taper_effect_acl.py with ReportLab, Matplotlib
and Arial Bold installed. Use --output FILE.pdf for a separate proof.
The tier counts are the same ones checked by paper/icml2027/build_defense.py.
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
    from .plot_taper_effect_en import ATTACK_MODELS, ATTACKS, DATA
else:
    from plot_taper_effect_en import ATTACK_MODELS, ATTACKS, DATA


OUTPUT = Path(__file__).resolve().parents[2] / "paper/acl/figures/taper_effect_vertical_en.pdf"
WIDTH, HEIGHT = 460, 260
LEFT, AXIS, BASE, TOP = 44, 40.5, 220.8, 35.5
Y_MAX, Y_STEP = 1200, 300
PITCH, BAR_WIDTH, DATA_GAP = 16, 14.5, 16.25
TOTAL_SIZE, LEGEND_SIZE = 12, 12.5
# Use slightly narrower numerals so three-digit totals fit at column width.
TOTAL_XSCALE = .88
SUBTOTAL_Y, METHOD_Y = 234.8, 252.7
INK, MUTED, RULE = "#1A2734", "#384859", "#9EAFBC"
LABELS = {"none": "no-defense", "DS": "TAPER (DS)", "Qwen": "TAPER (Qwen)"}
# Light to dark: V1, V2, V3, followed by the color for totals.
COLORS = {
    "none": ("#F3B6A5", "#DC705E", "#912F2B", "#9D372C"),
    "DS":   ("#A2BFDD", "#4474A7", "#153C65", "#204F82"),
    "Qwen": ("#A6DBCD", "#3EA792", "#0C5D54", "#086857"),
}


def layout():
    """Transpose tier-by-attack counts and place the 21 equal-width columns."""
    x = LEFT
    for dataset, series in DATA.items():
        start, groups = x, []
        for index, attack in enumerate(ATTACKS):
            if index:
                # The long ADDUCE label needs extra space in two-bar groups.
                x += 12.25 if len(series) == 2 and attack == "CoT" else 4.5
            columns = []
            for model, tiers in series.items():
                counts = tuple(tier[index] for tier in tiers)
                columns.append((x + PITCH / 2, model, counts))
                x += PITCH
            groups.append((attack, columns))
        yield dataset, start, x, groups
        x += DATA_GAP


def render():
    """Return a deterministic, vector-only PDF. Coordinates start at the top left."""
    font = findfont(FontProperties(family="Arial", weight="bold"), fallback_to_default=False)
    pdfmetrics.registerFont(TTFont("Bold", font))
    buffer = BytesIO()
    c = Canvas(buffer, pagesize=(WIDTH, HEIGHT), invariant=1, pageCompression=1,
               initialFontName="Bold", lang="en")
    c.setTitle("TAPER | Unique valid claims by value tier")
    c.setAuthor("")

    def text(x, y, value, size, color=INK, align="center"):
        c.setFillColor(HexColor(color))
        c.setFont("Bold", size)
        draw = {"center": c.drawCentredString, "right": c.drawRightString, "left": c.drawString}
        draw[align](x, HEIGHT - y - .354 * size, str(value))

    def box(x, y, width, height, color):
        if height > 0:
            c.setFillColor(HexColor(color))
            c.rect(x, HEIGHT - y - height, width, height, fill=1, stroke=0)

    def line(x1, y1, x2, y2, color, width, dash=()):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.setDash(list(dash))
        c.line(x1, HEIGHT - y1, x2, HEIGHT - y2)

    def method(x, attack):
        if attack != "CoT_N":
            text(x, METHOD_Y, attack, 11 if attack == "ADDUCE" else 12)
            return
        w = pdfmetrics.stringWidth("CoT", "Bold", 12)
        x -= (w + .6 + pdfmetrics.stringWidth("N", "Bold", 8.6)) / 2
        text(x, METHOD_Y, "CoT", 12, align="left")
        text(x + w + .6, METHOD_Y + 3.8, "N", 8.6, align="left")

    datasets = list(layout())
    scale = (BASE - TOP) / Y_MAX
    c.saveState()
    c.translate(7.5, HEIGHT - (BASE + TOP) / 2)
    c.rotate(90)
    c.setFillColor(HexColor(INK))
    c.setFont("Bold", 13)
    c.drawCentredString(0, -4.6, "Unique valid claims")
    c.restoreState()
    for value in range(0, Y_MAX + 1, Y_STEP):
        y = BASE - value * scale
        tick = f"{value / 1000:g}k" if value >= 1000 else value
        text(AXIS - 4, y, tick, 10.7, MUTED, "right")
        line(AXIS - 2, y, AXIS, y, MUTED, .75)
    line(AXIS, TOP, AXIS, BASE, MUTED, .75)
    line(AXIS, BASE + .38, datasets[-1][2], BASE + .38, MUTED, .76)

    # The diamond identifies the V2+V3 row in the ACL caption. Drawing the
    # marker directly avoids substituting another font for the missing glyph.
    box(0, SUBTOTAL_Y - 8.6, WIDTH, 17.2, "#EAF0F5")
    cx, cy, r = AXIS - 10, HEIGHT - SUBTOTAL_Y, 4.25
    diamond = c.beginPath()
    diamond.moveTo(cx, cy + r)
    diamond.lineTo(cx + r, cy)
    diamond.lineTo(cx, cy - r)
    diamond.lineTo(cx - r, cy)
    diamond.close()
    c.setFillColor(HexColor(INK))
    c.drawPath(diamond, fill=1, stroke=0)

    for dataset, left, right, groups in datasets:
        center = (left + right) / 2
        text(center, 7.5, dataset, 16.2)
        text(center, 24, f"({ATTACK_MODELS[dataset]})", 13.3, MUTED)
        if left > LEFT:
            divider = left - DATA_GAP / 2
            line(divider, 0, divider, HEIGHT, RULE, .7, (2.5, 2.5))
        for attack, columns in groups:
            mid = (columns[0][0] + columns[-1][0]) / 2
            if len(columns) == 2:
                mid += {"ADDUCE": 2, "CoT": 1.4}.get(attack, 0)
            method(mid, attack)
            previous = None
            for x, model, tiers in columns:
                palette = COLORS[model]
                total, bottom = sum(tiers), BASE
                # V3 and V2 share a zero baseline across defenses.
                for k in (2, 1, 0):
                    height = tiers[k] * scale
                    box(x - BAR_WIDTH / 2, bottom - height, BAR_WIDTH, height, palette[k])
                    bottom -= height
                label = f"{total:,}"
                half = pdfmetrics.stringWidth(label, "Bold", TOTAL_SIZE) * TOTAL_XSCALE / 2
                label_x = x
                if previous is not None:
                    # Keep totals clear of taller bars and close pairs such as 184 and 203.
                    prev_top, prev_right = previous
                    if prev_top < bottom:
                        label_x = max(label_x, x - PITCH + BAR_WIDTH / 2 + 1 + half)
                    if abs(prev_top - bottom) < TOTAL_SIZE:
                        label_x = max(label_x, prev_right + 1.7 + half)
                previous = bottom, label_x + half
                c.saveState()
                c.translate(label_x, HEIGHT - bottom + 4.2)
                c.scale(TOTAL_XSCALE, 1)
                c.setFillColor(HexColor(palette[3]))
                c.setFont("Bold", TOTAL_SIZE)
                c.drawCentredString(0, 0, label)
                c.restoreState()
                text(x, SUBTOTAL_Y, sum(tiers[1:]), 10.3, palette[3])

    # Legend columns give value tiers and rows give the defense settings.
    x, y = LEFT + 4, 55
    tier_centers = [x + 100 + i * 19 for i in range(3)]
    for i, tx in enumerate(tier_centers):
        text(tx, y, f"V{i + 1}", LEGEND_SIZE)
    for j, (model, label) in enumerate(LABELS.items()):
        cy = y + 16 * (j + 1)
        text(x, cy, label, LEGEND_SIZE, align="left")
        for tx, color in zip(tier_centers, COLORS[model][:3]):
            box(tx - 8.5, cy - 6, 17, 12, color)
    c.showPage()
    c.save()
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    target = parser.parse_args().output
    pdf = render()
    if not target.exists() or target.read_bytes() != pdf:
        target.write_bytes(pdf)
    print(target)
