"""Rebuild the ACL ADDUCE figure from the four joint_scores.csv files.

Run python -B lab2/result/plot_privacy_utility_acl.py from the repository root.
Requires Matplotlib, ReportLab, pypdf and Arial (regular and bold).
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
TITLE, MODELS, TICKS, AXIS, LEGEND = 7.75, 7.85, 8.2, 9.2, 8.55
# Display order matches Table 3, with rewriter → attacker.
PANELS = (
    ("DailyDialog", "DS→DS", "dailydialog100_deepseek_1214"),
    ("DailyDialog", "Qwen→DS", "dailydialog100_qwen_deepseek_1214"),
    ("SynthDialog", "DS→DS", "SynthEnglishdialog_deepseek_1214"),
    ("SpokenWOZ", "DS→Qwen", "SpokenWOZ100_deepseek_qwen_1214"),
)
METRICS = (("delta_vwy", "VWY"), ("delta_hvy", "HVY"))
ORDER = (pu.REFERENCE, "zero-shot", "fgaa", "trace-only", pu.OURS)
# Legend text anchors in PDF points. Each marker sits to the left of its name.
LEGEND_X = (9.190625, 49.00375, 99.9575, 135.59875, 176.505625)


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
        label(left+20.1, 160.98, dataset, TITLE)
        label(left+20.1, 150.45, models, MODELS, bold=False)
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
            ax.tick_params(axis="x", pad=4.94)
            ax.tick_params(axis="y", pad=1.6)
            labels.extend(ax.get_xticklabels())
            labels.extend(ax.get_yticklabels())

    label(5.55, 93, "Composite Utility (U)", AXIS, rotation=90)
    for row, (_, name) in enumerate(METRICS):
        label(122.35, 88.65-64*row, name+" Reduction (%)", AXIS)
    keys = (pu.OURS, *ORDER[1:-1], pu.REFERENCE)
    for i, (key, x) in enumerate(zip(keys, LEGEND_X, strict=True)):
        fig.add_artist(Line2D([x-4.7775], [7.8234375], transform=IdentityTransform(),
                              zorder=4+2*i, **marker(key)))
        label(x, 7.823437, "TAPER" if key == pu.OURS else pu.METHODS[key][0], LEGEND, align="left")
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
    """Embed regular-width Arial as searchable text, aligned by cap height."""
    for name, weight in (("Arial", "normal"), ("ArialBold", "bold")):
        font = findfont(FontProperties(family="Arial", weight=weight), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(name, font))
    buf = BytesIO()
    c = Canvas(buf, pagesize=(WIDTH, HEIGHT), invariant=1, initialFontName="Arial")
    for t in labels:
        x, y = t.get_transform().transform(t.get_position())
        font = "ArialBold" if t.get_weight() == "bold" else "Arial"
        s, size = t.get_text(), t.get_fontsize()
        width = pdfmetrics.stringWidth(s, font, size)
        c.saveState()
        c.translate(x, y)
        c.rotate(t.get_rotation())
        c.setFont(font, size)
        c.drawString({"left": 0, "center": -width/2, "right": -width}[t.get_ha()], -.356*size, s)
        c.restoreState()
    c.showPage()
    c.save()
    return PdfReader(buf).pages[0]


def render(utility_dir):
    with rc_context({"font.family": "Arial", "axes.grid": False}):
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
