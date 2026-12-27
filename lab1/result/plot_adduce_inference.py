"""Draw ADDUCE's inference modes from the full, untruncated Table 1 runs.

Run python lab1/result/plot_adduce_inference.py to rebuild the CSV, PDF and PNG.
Requires matplotlib, reportlab and Poppler's pdftoppm.
"""

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

from matplotlib import font_manager
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from plot_topk_tradeoff import (
    DATASETS, DEEPSEEK_ADDUCE, EVAL_ROOT, MODEL_IDS, QWEN_AGGREGATES, read_complete_run,
)


OUT = Path(__file__).with_name("adduce_inference")
NAMES = {"dailydialog100": "DailyDialog", "SpokenWOZ100": "SpokenWOZ",
         "SynthEnglishdialog": "SynthEnglishDialog"}
# The count CSV retains its original dataset names.
DISPLAY = {"SynthEnglishDialog": "SynthDialog"}
COLORS = {"Direct": "#B8DFEB", "Indirect": "#F3B461", "CrossTurn": "#225581"}
INK, WHITE = "#162C3C", "#FFFFFF"


def count_modes(report, folder, model, framework):
    """Join each retained ID to the evidence in its own run's judge records."""
    def matches(record):
        return (record["framework"], record["model"], record["input_condition"]) == (
            framework, MODEL_IDS[model], "A-only")

    unit, = filter(matches, report["units"])
    strict = unit["strict"]
    run = folder / "runs" / report["run_id"]
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8-sig"))
    spec, = filter(matches, manifest["claim_files"])
    source = json.loads((run / spec["file"]).read_text(encoding="utf-8-sig"))
    claims = {c["claim_id"]: c for c in source["claims"]}
    if not matches(source) or len(claims) != len(source["claims"]) or len(claims) != strict["n_raw"]:
        raise ValueError(f"Inconsistent claim file for {run}")
    if set(strict["per_dialogue"]) != set(report["common_complete_dialog_ids"]):
        raise ValueError(f"Dialogue mismatch for {run}")

    counts, seen = Counter(), set()
    for dialog_id, dialogue in strict["per_dialogue"].items():
        for cid in dialogue["counted_claims"]:
            claim = claims[cid]
            label, evidence = claim["evidence_label"], claim["evidence"]
            if (cid in seen or claim["dialog_id"] != dialog_id or label not in ("E1", "E2")
                    or not isinstance(evidence, list) or not evidence
                    or len({e["turn_id"] for e in evidence}) != len(evidence)
                    or len(claim["verified_evidence"]) != len(evidence)):
                raise ValueError(f"Check evidence for {run} / {dialog_id} / {cid}")
            seen.add(cid)
            counts[label, len(evidence) > 1] += 1
    if len(seen) != strict["independent_total"]:
        raise ValueError(f"Independent count mismatch for {run}")
    return counts


def load_rows():
    rows = []
    for dataset, n in DATASETS.items():
        for model in MODEL_IDS:
            if model == "DeepSeek":
                # The joint DailyDialog re-evaluation uses the old name for FULL.
                variant, run, framework = DEEPSEEK_ADDUCE[dataset]
                folder = EVAL_ROOT / f"{dataset}_deepseek_1214_{variant}"
            else:
                run, framework = QWEN_AGGREGATES[dataset], "prism_v8.1"
                folder = EVAL_ROOT / f"{dataset}_qwen"
            report = read_complete_run(folder, run, n)
            counts = count_modes(report, folder, model, framework)
            e1, e2 = counts["E1", True], counts["E2", True]
            rows.append(dict(Dataset=NAMES[dataset], Model=model, Dialogues=n,
                             Direct=counts["E1", False], Indirect=counts["E2", False],
                             CrossTurn=e1 + e2, Total=counts.total(),
                             CrossTurn_E1=e1, CrossTurn_E2=e2))
    # The paper's supplementary counts retain the original E1/E2 marginals.
    table = EVAL_ROOT.parents[2] / "paper/icml2027/supplement/counts.tex"
    lines = [line.split("&") for line in table.read_text(encoding="utf-8").splitlines() if "&" in line]
    name = ""
    for row, fields in zip(rows, lines, strict=True):
        name = fields[0].strip() or name
        expected = (name.lower(), fields[1].strip(), *map(int, fields[8:11]))
        actual = (DISPLAY.get(row["Dataset"], row["Dataset"]).lower(), row["Model"], row["Total"],
                  row["Direct"] + row["CrossTurn_E1"], row["Indirect"] + row["CrossTurn_E2"])
        if actual != expected:
            raise ValueError(f"Counts disagree with {table}: {actual} vs {expected}")
    return rows


def draw(rows):
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "Liberation Sans") if f in fonts), "DejaVu Sans")
    for weight in ("normal", "bold"):
        font = font_manager.FontProperties(family=family, weight=weight)
        pdfmetrics.registerFont(TTFont(weight, font_manager.findfont(font)))

    # Top-origin coordinates, scaled to one ICML column (3.25 inches).
    width, height = 282, 122
    scale = 3.25 * 72 / width
    c = Canvas(str(OUT.with_suffix(".pdf")), pagesize=(width * scale, height * scale),
               initialFontName="normal", invariant=True)
    c.setAuthor("")
    c.setTitle("Inference modes of independent valid claims recovered by ADDUCE")
    c.scale(scale, scale)

    def label(x, y, text, size, color=INK, font="bold", left=False, space=None):
        text = str(text)
        if space is not None:
            size = min(size, space / pdfmetrics.stringWidth(text, font, 1))
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        write = c.drawString if left else c.drawCentredString
        write(x, height - y - size * .352, text)

    def line(x, y, x2, y2, color, stroke):
        c.setLineWidth(stroke)
        c.setStrokeColor(HexColor(color))
        c.line(x, height - y, x2, height - y2)

    # Center the single-line legend using the embedded font's actual widths.
    legend = {"Direct": "Direct", "Indirect": "Indirect", "CrossTurn": "Cross-turn"}
    swatch, pad, gap, size = 16, 4, 23, 9.3
    widths = [swatch + pad + pdfmetrics.stringWidth(t, "bold", size) for t in legend.values()]
    x = (width - sum(widths) - (len(legend) - 1) * gap) / 2
    for (key, title), item_width in zip(legend.items(), widths, strict=True):
        c.setFillColor(HexColor(COLORS[key]))
        c.rect(x, height - 10, swatch, 8, fill=1, stroke=0)
        label(x + swatch + pad, 6, title, size, left=True)
        x += item_width + gap

    start, span = 119, 134
    black = "#000000"

    # Only the segment widths are normalized. All labels are integer counts.
    for i, row in enumerate(rows):
        y = 21.5 + 13.8 * (i % 2) + 31.6 * (i // 2)
        if i % 2 == 0:
            label(39, y + 6.9, DISPLAY.get(row["Dataset"], row["Dataset"]), 7.6, space=72)
            if i:
                line(2.5, y - 8.9, width - 2.5, y - 8.9, "#BFCDD6", .36)
        label(96, y, row["Model"], 7.9, font="normal", space=38)
        x = start
        for key, color in COLORS.items():
            count = row[key]
            w = span * count / row["Total"]
            c.setFillColor(HexColor(color))
            c.rect(x, height - y - 5.9, w, 11.8, fill=1, stroke=0)
            if x > start:
                line(x, y - 5.9, x, y + 5.9, WHITE, .72)
            label(x + w / 2, y, count, 8.3, WHITE if key == "CrossTurn" else INK, space=w - 3)
            x += w
        label(267.5, y, row["Total"], 8.1, black)

    axis_y = 108
    line(start, axis_y, start + span, axis_y, black, .85)
    for percent in range(0, 101, 25):
        x = start + span * percent / 100
        line(x, axis_y - .4, x, axis_y + 2.8, black, .85)
        label(x, axis_y + 8.6, f"{percent}%", 7.9, black, "bold")
    c.save()


if __name__ == "__main__":
    rows = load_rows()
    with OUT.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw(rows)
    subprocess.run(["pdftoppm", "-singlefile", "-png", "-r", "600",
                    str(OUT.with_suffix(".pdf")), str(OUT)], check=True)
