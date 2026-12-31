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
LEFT, AXIS, BASE, PEAK_Y = 23, 20.6, 220.8, 30.7
PITCH, DATA_GAP = 52 / 3, 15
SUBTOTAL_Y, METHOD_Y = 234.8, 252.7
INK, MUTED, RULE = "#1A2734", "#384859", "#9EAFBC"
LABELS = {"none": "No defense", "DS": "TAPER (DS)", "Qwen": "TAPER (Qwen)"}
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
    peak = max(sum(tiers) for _, _, _, groups in datasets
               for _, columns in groups for _, _, tiers in columns)
    scale = (BASE - PEAK_Y) / peak
    for value in (0, 250, 500, 750, 1000):
        text(AXIS - 2.7, BASE - value * scale, "1k" if value == 1000 else value,
             10.7, MUTED, "right")
    line(AXIS, PEAK_Y - 10, AXIS, BASE, MUTED, .75)
    line(AXIS, BASE + .38, WIDTH, BASE + .38, MUTED, .76)

    # The diamond identifies the V2+V3 row in the ACL caption. Drawing the
    # marker directly avoids substituting another font for the missing glyph.
    box(0, SUBTOTAL_Y - 8.6, WIDTH, 17.2, "#EAF0F5")
    cx, cy, r = AXIS / 2, HEIGHT - SUBTOTAL_Y, 4.25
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
        text(center, 6.5, dataset, 16.2)
        text(center, 23, f"({ATTACK_MODELS[dataset]})", 13.3, MUTED)
        if left > LEFT:
            line(left - 9, 0, left - 9, HEIGHT, RULE, .7, (2.5, 2.5))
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
                    box(x - PITCH / 2 + .5, bottom - height, PITCH - 1, height, palette[k])
                    bottom -= height
                label_x = x
                if previous is not None and abs(total - previous) * scale < 10 and total >= 100:
                    label_x += 2.1
                previous = total
                label = f"{total:,}"
                width = pdfmetrics.stringWidth(label, "Bold", 10.3)
                box(label_x - width / 2 - .5, bottom - 13, width + 1, 11, "#FFFFFF")
                text(label_x, bottom - 7.7, label, 10.3, palette[3])
                text(x, SUBTOTAL_Y, sum(tiers[1:]), 10.3, palette[3])

    # Legend columns give value tiers and rows give the defense settings.
    x, y = LEFT + 7, 41.5
    box(x - 4, y - 8, 157, 60, "#FFFFFF")
    for i in range(3):
        text(x + 96 + i * 21, y, f"V{i + 1}", 11.4)
    for j, (model, label) in enumerate(LABELS.items()):
        cy = y + 14.5 * (j + 1)
        text(x, cy, label, 11.55, align="left")
        for k, color in enumerate(COLORS[model][:3]):
            box(x + 96 + k * 21 - 9.5, cy - 5.6, 19, 11.2, color)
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
