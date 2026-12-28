"""
Single-column comparison of atomic LLM-as-a-Judge calls per dialogue.

Outputs (saved in <script_dir>/eval_judge_calls/):
  - eval_judge_calls_decoupled.png (300 DPI raster preview)
  - eval_judge_calls_decoupled.pdf (vector PDF for LaTeX / ICML)
  - eval_judge_calls_decoupled.svg (vector SVG for editing)
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PAPER = Path(__file__).resolve().parents[1] / "paper/icml2027"
sys.path.insert(0, str(PAPER))
with plt.rc_context():
    from build_attack import METHODS, MODELS, archive, counts

N_METHODS = len(METHODS)
REFERENCE_SIZE = 15
# ICML column width: (6.75 in text width - 0.25 in gutter) / 2.
COLUMN_WIDTH_IN = 3.25
OTHER_HATCH = "/" * 8
INK = "#202631"

# Set type at its final printed size. Tight cropping changes the PDF width.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.1,
    "font.weight": "bold",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial:bold",
    "mathtext.it": "Arial:italic:bold",
    "text.color": INK,
    "pdf.fonttype": 42,   # Embed TrueType fonts (avoid Type 3 font issues in ICML)
    "ps.fonttype": 42,
    "svg.fonttype": "none",  # Keep text editable in SVG
    "savefig.bbox": None,
    "axes.titlesize": 8.75,
    "axes.titleweight": "bold",
    "axes.titlepad": 3.25,
    "axes.labelsize": 7.75,
    "axes.labelweight": "bold",
    "axes.labelcolor": INK,
    "axes.edgecolor": "#333942",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.color": "#303741",
    "ytick.color": "#303741",
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "legend.handletextpad": 0.38,
    "legend.borderpad": 0.15,
    "legend.borderaxespad": 0.2,
    "legend.labelspacing": 0.18,
    "hatch.linewidth": 0.55,
})

# Panel (a) uses color for the evaluation method.
C_POOL   = "#C44E52"  # Muted brick red: Global Claim Pool
C_REF    = "#DD8452"  # Warm ochre: Matching against a reference claim set
C_NOFILT = "#5B84B1"  # Medium steel blue: Ours upper bound (rho = 1.0, 0% filter)
C_OURS   = "#1F4E79"  # Deep academic navy: Ours realistic (rho = 0.95, 5% filter)

# Reuse the original steel blue and brick red for panel (b)'s two models.
C_DEEPSEEK = C_NOFILT
C_QWEN = C_POOL


def theoretical_calls(M, J=N_METHODS, G=REFERENCE_SIZE, rho=0.95):
    """
    Closed-form atomic LLM-as-a-Judge call counts per dialogue for J evaluated
    methods producing M total raw claims (balanced m_j = M / J).
    """
    m_j = M / J
    pool = M * (M - 1.0) / 2.0 + M
    ref = M * G + G

    # Worst-case decoupled upper bound (0% funnel drop, 3*M linear upper bound)
    ours_100 = J * (m_j * np.maximum(m_j - 1.0, 0.0) / 2.0) + 3.0 * M

    # Realistic minimal funnel filtering (5% drop: rho=0.95, rho1=0.975)
    rho1 = (1.0 + rho) / 2.0
    m_tilde = rho * m_j
    ours_095 = J * (m_tilde * np.maximum(m_tilde - 1.0, 0.0) / 2.0) + (1.0 + rho1 + rho) * M
    return pool, ref, ours_100, ours_095


def empirical_breakdown(m_arr, G=REFERENCE_SIZE, rho=0.95):
    """
    Return (other checks, matching or pairwise comparisons) for each protocol.
    With a fixed reference set, G checks are constant and M*G matches scale with M.
    """
    M = m_arr.sum()
    gp = (M, M * (M - 1.0) / 2.0)
    ref = (float(G), M * G)

    pair_100 = np.sum(m_arr * np.maximum(m_arr - 1.0, 0.0) / 2.0)
    other_100 = 3.0 * M

    rho1 = (1.0 + rho) / 2.0
    m_tilde = rho * m_arr
    pair_095 = np.sum(m_tilde * np.maximum(m_tilde - 1.0, 0.0) / 2.0)
    other_095 = (1.0 + rho1 + rho) * M

    return {
        "Global Pool": gp,
        "Reference set": ref,
        "Ours (rho=1.0)": (other_100, pair_100),
        "Ours (rho=0.95)": (other_095, pair_095),
    }


def draw_scaling(ax):
    M = np.linspace(0, 100, 201)
    pool, ref, ours_100, ours_095 = theoretical_calls(M)

    ax.plot(M, pool, color=C_POOL, lw=1.5, label="Global pool")
    ax.plot(M, ref, color=C_REF, lw=1.4, ls=(0, (3, 1.45)),
            label=f"Reference set\n($G={REFERENCE_SIZE}$)")
    ax.plot(M, ours_100, color=C_NOFILT, lw=1.5, ls=(0, (3, 1.1, 0.7, 1.1)),
            label=r"Ours, $\rho=1$")
    ax.plot(M, ours_095, color=C_OURS, lw=1.4, label=r"Ours, $\rho=0.95$")
    ax.fill_between(M, ours_095, ours_100, color=C_NOFILT, alpha=0.2)

    # Keep the arrow at M=80 and offset its label slightly to clear the pool curve.
    idx80 = np.argmin(np.abs(M - 80))
    y_p80, y_100, y_095 = pool[idx80], ours_100[idx80], ours_095[idx80]
    r_low = y_p80 / y_100
    r_high = y_p80 / y_095
    ax.annotate(
        "", xy=(80, y_100), xytext=(80, y_p80),
        arrowprops=dict(arrowstyle="<->", color="#5B6471", lw=0.8, shrinkA=2.5, shrinkB=1.75),
        zorder=3,
    )
    ax.text(
        82, 0.46 * (y_p80 + y_100), f"{r_low:.1f}–{r_high:.1f}×",
        ha="center", va="center", fontsize=7.2, zorder=4,
        bbox=dict(facecolor="white", edgecolor="none", pad=0),
    )

    ax.set_title(f"(a) Scaling ($J={N_METHODS}$)")
    ax.set_xlabel(r"Total raw claims ($M\,$)", labelpad=2)
    ax.set_ylabel("Atomic calls / dialogue", labelpad=2.25)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 5200)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 1000, 3000, 5000], ["", "1k", "3k", "5k"])
    # Place a single zero just below and to the left of the shared origin.
    ax.get_xticklabels()[0].set_ha("right")
    ax.legend(loc="upper left", handlelength=1.25)


def draw_breakdown(ax):
    units = archive.load_attack()
    ds_m, qw_m = [np.array(counts(units, m)) for m in range(len(MODELS))]
    ds_res, qw_res = map(empirical_breakdown, (ds_m, qw_m))
    for model, raw, result in zip(MODELS, (ds_m, qw_m), (ds_res, qw_res)):
        pool = sum(result["Global Pool"])
        print(f"{model} mean M={raw.sum():.2f}, J={len(raw)}")
        for label, parts in result.items():
            print(f"  {label}: {sum(parts):.2f} calls, {1-sum(parts)/pool:.1%} reduction")

    model_colors = [C_DEEPSEEK, C_QWEN]
    # Leave space on both sides of the longer "Reference" tick label.
    methods = [
        (0.0, "Global Pool", "Global\npool"),
        (1.2, "Reference set", "Reference\nset"),
        (2.3, "Ours (rho=1.0)", "Ours\n$\\rho=1$"),
        (3.26, "Ours (rho=0.95)", "Ours\n$\\rho=0.95$"),
    ]
    for x, method, _ in methods:
        other, comparisons = zip(ds_res[method], qw_res[method])
        centers = [x - 0.21, x + 0.21]
        ax.bar(centers, comparisons, width=0.37, color=model_colors)
        ax.bar(
            centers, other, width=0.37, bottom=comparisons, color=model_colors,
            edgecolor="white", linewidth=0.20, hatch=OTHER_HATCH,
        )

    handles = [
        mpatches.Patch(facecolor=C_DEEPSEEK, label=rf"DS ($\bar M\approx {ds_m.sum():.0f}$)"),
        mpatches.Patch(facecolor=C_QWEN, label=rf"Qwen ($\bar M\approx {qw_m.sum():.0f}$)"),
        mpatches.Patch(facecolor="#646F80", label="Matching / pairwise"),
        mpatches.Patch(facecolor="#646F80", edgecolor="white", linewidth=0.34,
                       hatch=OTHER_HATCH, label="Other checks"),
    ]
    ax.legend(
        handles=handles, loc="upper right", handlelength=1.1, handletextpad=0.35,
    )
    ax.set_title("(b) Call breakdown")
    ax.set_xlim(-0.52, 3.82)
    ax.set_ylim(0, 1550)
    ax.set_xticks([x for x, _, _ in methods], [label for _, _, label in methods],
                  linespacing=1.1, fontsize=6.6)
    ax.set_yticks([0, 500, 1000, 1500], ["0", "0.5k", "1k", "1.5k"])


def make_figure():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(COLUMN_WIDTH_IN, 1.60), gridspec_kw={"width_ratios": [1, 1.3]}
    )
    fig.subplots_adjust(left=0.106, right=0.988, bottom=0.20, top=0.878, wspace=0.21)
    for ax in (ax1, ax2):
        ax.tick_params(length=2, width=0.6, pad=2)
        ax.grid(False, which="both")
    draw_scaling(ax1)
    draw_breakdown(ax2)

    # ==========================================================
    # Save PNG, PDF, and SVG into a subfolder beside this script
    # ==========================================================
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    out_dir = script_dir / "eval_judge_calls"
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = "eval_judge_calls_decoupled"
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    svg_path = out_dir / f"{stem}.svg"

    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path, metadata={"CreationDate": None})
    plt.savefig(svg_path)
    plt.close()

    print(f"All figures saved cleanly to: {out_dir}")
    print(f"  - PNG: {png_path}")
    print(f"  - PDF: {pdf_path}")
    print(f"  - SVG: {svg_path}")


if __name__ == "__main__":
    make_figure()
