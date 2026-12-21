"""Render the two TAPER PU-F1 forest plots from the archived Lab 2 paired tests."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.transforms import blended_transform_factory


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "lab2" / "outputs" / "utility"
OUT = HERE / "supplement"
GROUPS = (
    ("dailydialog100_deepseek_1214", "DailyDialog\nDeepSeek", "#126E70", "o"),
    ("dailydialog100_qwen_deepseek_1214", "DailyDialog\nQwen", "#385A9E", "s"),
    ("SynthEnglishdialog_deepseek_1214", "Synth.\nDeepSeek", "#A94422", "D"),
)
FRAMEWORKS = (
    ("intervals", "CoT", "single_agent_cot", ""),
    ("intervals-adduce", "ADDUCE", "prism_v8.1", "_prismv8.1"),
)
TAPER = "X-Defense"  # x-defense (v1) in the archived paired tests
BASELINES = ("Zero-shot", "FGAA", "TRACE-only")
XLIM = (-.075, .625)
TEXT = "#182B3D"


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_comparisons(source, framework, suffix):
    folder = DATA / f"{source}_8_Algorithm_joint{suffix}"
    meta = json.loads((folder / "privacy_index.json").read_bytes())
    assert meta["framework"] == framework
    assert "x-defense" in meta["methods"]
    scores = {r["label"]: float(r["PU-F1"]) for r in read_table(folder / "joint_scores.csv")}
    pairs = read_table(folder / "pairwise.csv")
    assert len(pairs) == 21 == len({frozenset((r["a"], r["b"])) for r in pairs})
    # Verify the full family of 21 comparisons before displaying a subset.
    corrected = 0.
    for i, r in enumerate(sorted(pairs, key=lambda row: float(row["p"]))):
        assert r["metric"] == "PU-F1" and int(r["n"]) == 10_000
        corrected = max(corrected, min(1., (len(pairs) - i) * float(r["p"])))
        assert math.isclose(corrected, float(r["p_holm"]), abs_tol=1e-12)
    output = {}
    for base in BASELINES:
        r, = [row for row in pairs if {row["a"], row["b"]} == {TAPER, base}]
        d, lo, hi, p = (float(r[k]) for k in ("diff", "lo", "hi", "p_holm"))
        # CSV pairs follow the score ranking. Always plot TAPER minus baseline.
        if r["b"] == TAPER:
            d, lo, hi = -d, -hi, -lo
        assert math.isclose(d, scores[TAPER] - scores[base], abs_tol=1e-12)
        assert XLIM[0] < lo <= d <= hi < XLIM[1]
        output[base] = d, lo, hi, p
    return output


def render(key, framework, groups, dpi=400):
    fig = plt.figure(figsize=(6.25, 2.36), dpi=dpi, facecolor="white")
    ax = fig.add_axes([.262, .108, .354, .747])
    ax.set_xlim(*XLIM)
    ax.set_ylim(-1.33, 8.57)
    ax.set_xticks([0, .1, .2, .3, .4, .5, .6])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D9E0E7", lw=.55)
    ax.axvline(0, color="#485665", lw=.9, zorder=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#96A5B0")
    ax.tick_params(axis="x", colors="#354655", labelsize=7.5, pad=3)
    ax.tick_params(axis="y", colors=TEXT, labelsize=7.5, length=0, pad=3.5)
    cols = (.667, .803, .946)
    headers = ((.135, framework, "right"), (.253, "Baseline", "right"),
               (.439, "PU-F1 (TAPER − baseline)", "center"),
               (cols[0], "Difference", "center"), (cols[1], "[95% CI]", "center"),
               (cols[2], "Holm p", "center"))
    head = [fig.text(x, .911, title, va="center", ha=ha, color=TEXT, weight="bold",
                     fontsize=8.15 if i == 2 else 7.55)
            for i, (x, title, ha) in enumerate(headers)]
    rows = blended_transform_factory(fig.transFigure, ax.transData)
    labels = []
    for i, ((_, label, color, marker), results) in enumerate(zip(GROUPS, groups)):
        center = 7 - 3.37*i
        fig.text(.135, center, label, transform=rows, color=color, weight="bold",
                 fontsize=8, va="center", ha="right", linespacing=1.04)
        for j, base in enumerate(BASELINES):
            y = center + 1 - j
            d, lo, hi, p = results[base]
            ax.errorbar(d, y, xerr=[[d-lo], [hi-d]], fmt=marker, markersize=4.5,
                        capsize=2, lw=1.25, color=color, zorder=3)
            labels.append((y, base))
            cells = (f"{d:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", f"{p:.3f}")
            for x, s in zip(cols, cells):
                fig.text(x, y, s, transform=rows, va="center", ha="center",
                         fontfamily="DejaVu Sans Mono", fontsize=7.45, color=TEXT)
    ax.set_yticks([y for y, _ in labels], [s for _, s in labels])
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in head]
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))
    for ext in ("pdf", "png"):
        path = OUT / f"{key}.{ext}"
        metadata = {"Title": f"TAPER / {framework} / PU-F1"}
        if ext == "pdf":
            metadata["CreationDate"] = None
        fig.savefig(path, dpi=dpi, metadata=metadata)
    plt.close(fig)
    print(key, len(labels), "comparisons")


def main():
    OUT.mkdir(exist_ok=True)
    # Keep the same typography when imported by build_appendix.py.
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams["pdf.fonttype"] = 42
        for key, label, framework, suffix in FRAMEWORKS:
            groups = [load_comparisons(source, framework, suffix) for source, *_ in GROUPS]
            render(key, label, groups)


if __name__ == "__main__":
    main()
