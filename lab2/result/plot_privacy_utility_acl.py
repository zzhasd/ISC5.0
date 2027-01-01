"""Rebuild the ACL ADDUCE figure from the four joint_scores.csv files.

Run python -B lab2/result/plot_privacy_utility_acl.py from the repository root.
Requires Matplotlib, ReportLab, pypdf and Segoe UI (regular and bold).
Use --output FILE.pdf to write a proof without replacing the paper figure.
"""
import argparse
from io import BytesIO
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfFile, RendererPdf
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.transforms import IdentityTransform
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, DecodedStreamObject, NameObject
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

if __package__:
    from . import plot_privacy_utility as pu
else:
    import plot_privacy_utility as pu


OUTPUT = Path(__file__).resolve().parents[2] / "paper/acl/figures/privacy_utility_adduce.pdf"
WIDTH, HEIGHT = 224, 166
# The ACL column is 77 mm (218.27 PDF points), so 8.75 pt prints at 8.53 pt.
FAMILY = "Segoe UI"
TITLE, MODELS, TICKS, AXIS, LEGEND = 8.75, 9.2, 9.35, 10.0, 9.2
# Display order matches Table 3, with rewriter → attacker.
PANELS = (
    ("DailyDialog", "DS→DS", "dailydialog100_deepseek_1214"),
    ("DailyDialog", "Qwen→DS", "dailydialog100_qwen_deepseek_1214"),
    ("SynthDialog", "DS→DS", "SynthEnglishdialog_deepseek_1214"),
    ("SpokenWOZ", "DS→Qwen", "SpokenWOZ100_deepseek_qwen_1214"),
)
METRICS = (("delta_vwy", "VWY"), ("delta_hvy", "HVY"))
ORDER = (pu.REFERENCE, "zero-shot", "fgaa", "trace-only", pu.OURS)
# Keep all eight panel rectangles fixed. Give the longer right-hand titles
# enough space by using part of the top-left margin for the first heading.
TITLE_X = (44.85, 94.55, 145.2, 197.63)
TITLE_TRACKING = -0.18
# Marker center and text start, with equal space between adjacent legend items.
LEGEND_X = ((5.02, 10.39), (44.55, 48.25), (96.36, 100.06),
            (130.07, 133.77), (169.22, 174.12))


def marker(key):
    _, symbol, color = pu.METHODS[key]
    return dict(marker=symbol, linestyle="none", clip_on=False,
                markersize=7.8 if key == pu.OURS else 4.3,
                markerfacecolor="white" if key == pu.REFERENCE else color,
                markeredgecolor=color if key == pu.REFERENCE else "white",
                markeredgewidth=.6 if key == pu.REFERENCE else .35)


def layout(utility_dir):
    """One display unit equals one PDF point, including the transformed ticks."""
    fig = Figure(figsize=(WIDTH/72, HEIGHT/72), dpi=72)
    labels = []

    def label(x, y, text, size, bold=True, align="center", rotation=0):
        labels.append(fig.text(x/WIDTH, y/HEIGHT, text, size=size, ha=align, va="center",
                               weight="bold" if bold else "normal", rotation=rotation))

    for col, (dataset, models, prefix) in enumerate(PANELS):
        scores = pu.read_scores(utility_dir / (prefix + "_8_Algorithm_joint_prismv8.1"))
        left = 28 + 49.5*col
        label(TITLE_X[col], 161.48, dataset, TITLE)
        label((TITLE_X[col] + left + 20.1) / 2, 150.48, models, MODELS, bold=False)
        for row, (field, _) in enumerate(METRICS):
            bottom = 107 - 64*row
            ax = fig.add_axes([left/WIDTH, bottom/HEIGHT, 40.2/WIDTH, 36/HEIGHT])
            points = {k: (100*scores[k][field], scores[k]["U_comp"]) for k in ORDER}
            front = pu.pareto_frontier(list(points.values()))
            ax.plot(*zip(*front), color="#7D8B98", lw=.85, ls=(0, (2, 2)), zorder=1)
            for key, xy in points.items():
                ax.plot(*xy, **marker(key))
            ax.set(xlim=(-11, 106), ylim=(.58, 1.048), xticks=[0, 50, 100], yticks=[.6, .8, 1.])
            ax.yaxis.set_major_formatter("{x:.1f}")
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_linewidth(.6)
            ax.tick_params(labelsize=TICKS, length=1.8, width=.55, labelleft=col == 0)
            ax.tick_params(axis="x", pad=5.29)
            ax.tick_params(axis="y", pad=1.6)
            labels.extend(ax.get_xticklabels())
            labels.extend(ax.get_yticklabels())

    label(5.3, 93, "Composite Utility (U)", AXIS, rotation=90)
    for row, (_, name) in enumerate(METRICS):
        label(122.35, 88.15-64*row, name+" Reduction (%)", AXIS)
    keys = (pu.OURS, *ORDER[1:-1], pu.REFERENCE)
    for i, (key, (mx, x)) in enumerate(zip(keys, LEGEND_X, strict=True)):
        fig.add_artist(Line2D([mx], [7.45], transform=IdentityTransform(),
                              zorder=4+2*i, **marker(key)))
        label(x, 7.45, "TAPER" if key == pu.OURS else pu.METHODS[key][0], LEGEND, align="left")
        labels[-1].set_zorder(5+2*i)
    return fig, labels


class PlotRenderer(RendererPdf):
    """Leave text to ReportLab, keeping the Matplotlib vector paths intact."""
    def draw_text(self, gc, *args, **kwargs):
        self.check_gc(gc, gc.get_rgb())


def artwork(fig):
    buf = BytesIO()
    pdf = PdfFile(buf)
    pdf.newPage(WIDTH/72, HEIGHT/72)
    renderer = PlotRenderer(pdf, 72, HEIGHT/72, WIDTH/72)
    fig.draw(renderer)
    renderer.finalize()
    pdf.finalize()
    pdf.close()
    return PdfReader(buf).pages[0]


def typography(labels):
    """Embed regular-width Segoe UI as searchable text, aligned by cap height."""
    for name, weight in (("SegoeUI", "normal"), ("SegoeUIBold", "bold")):
        font = findfont(FontProperties(family=FAMILY, weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    buf = BytesIO()
    c = Canvas(buf, pagesize=(WIDTH, HEIGHT), invariant=1, initialFontName="SegoeUI")
    datasets = {dataset for dataset, _, _ in PANELS}
    for t in labels:
        x, y = t.get_transform().transform(t.get_position())
        font = "SegoeUIBold" if t.get_weight() == "bold" else "SegoeUI"
        s, size = t.get_text(), t.get_fontsize()
        spacing = TITLE_TRACKING if s in datasets else 0
        width = pdfmetrics.stringWidth(s, font, size) + spacing * (len(s) - 1)
        c.saveState()
        c.translate(x, y)
        c.rotate(t.get_rotation())
        c.setFont(font, size)
        c.drawString({"left": 0, "center": -width/2, "right": -width}[t.get_ha()],
                     -.354*size, s, charSpace=spacing)
        c.restoreState()
    c.showPage()
    c.save()
    return PdfReader(buf).pages[0]


def render(utility_dir):
    with rc_context({"font.family": FAMILY, "axes.grid": False}):
        fig, labels = layout(utility_dir)
        art = artwork(fig)
        writer = PdfWriter()
        page = writer.add_page(typography(labels))
        writer.add_metadata({"/Title": "ADDUCE | privacy and utility"})
        page["/Resources"][NameObject("/ExtGState")] = art["/Resources"]["/ExtGState"].clone(writer)
        # Serialize the drawing operators with the same precision as the ACL PDF.
        paths = ContentStream(None, writer)
        paths.operations = art.get_contents().operations
        content = DecodedStreamObject()
        content.set_data(b"q\n" + paths.get_data() + b"\nQ\n" + page.get_contents().get_data())
        page.replace_contents(content)
        page.compress_content_streams()
        buf = BytesIO()
        writer.write(buf)
        return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utility-dir", type=Path, default=pu.UTILITY_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    pdf = render(args.utility_dir)
    if not args.output.exists() or args.output.read_bytes() != pdf:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(pdf)
    print(args.output.resolve())
