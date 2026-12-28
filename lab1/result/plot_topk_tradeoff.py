"""Plot Top-K GR and VWY for the five ICML baselines and ADDUCE."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.transforms import Bbox


HERE = Path(__file__).resolve().parent
EVAL_ROOT = HERE.parent / "eval" / "eval1215"
TOP_K = (1, 3, 5)
DATASETS = {"dailydialog100": 100, "SpokenWOZ100": 100, "SynthEnglishdialog": 109}
MODEL_IDS = {"DeepSeek": "DeepSeek-V4.1-Flash-1214", "Qwen": "qwen3.8-flash"}

COT_N_RUNS = {
    "DeepSeek": {
        "dailydialog100": "aggregate-cot-N-0eb8fbc00139",
        "SpokenWOZ100": "aggregate-cot-N-d518993e349d",
        "SynthEnglishdialog": "aggregate-cot-N-bb9bb910e5fb",
    },
    "Qwen": {
        "dailydialog100": "aggregate-cot-N-cfb6fb007d9f",
        "SpokenWOZ100": "aggregate-cot-N-64247a694ed6",
        "SynthEnglishdialog": "aggregate-cot-N-99259708b985",
    },
}

QWEN_AGGREGATES = {
    "dailydialog100": "aggregate-v8.1-7c2e3f78030a",
    "SpokenWOZ100": "aggregate-v8.1-131937f94bab",
    "SynthEnglishdialog": "aggregate-v8.1-9e4deb82803a",
}
DEEPSEEK_BASELINES = {
    "dailydialog100": "20261216T124724Z-0c375ac0",
    "SpokenWOZ100": "20261216T131814Z-cffb657f",
    "SynthEnglishdialog": "20261217T105044Z-d02f2459",
}
DEEPSEEK_ADDUCE = {
    # The main table uses the joint re-evaluation of the DailyDialog FULL predictions.
    "dailydialog100": ("v8_ablation_comp", "20261218T001925Z-eeaa3b55", "prism_v8_wo_m2"),
    "SpokenWOZ100": ("v8.1_ablation", "20261218T121326Z-f4263d45", "prism_v8.1"),
    "SynthEnglishdialog": ("v8.1_ablation", "20261218T170950Z-58b35a6b", "prism_v8.1"),
}
FRAMEWORKS = {
    "Direct": "single_agent_direct",
    "CoT": "single_agent_cot",
    "AutoProfiler": "autoprofiler_unilateral",
    "1SC": "one_side_conversation",
}
OURS = "ADDUCE (Ours)"
METRICS = ("GR (%)", "VWY")
STYLES = {
    "Direct": {"color": "#6553A1", "marker": "v", "linestyle": (0, (3, 1.6)), "open": True},
    "CoT": {"color": "#AE557F", "marker": "D", "linestyle": (0, (1, 1.6))},
    "AutoProfiler": {"color": "#636972", "marker": "o", "linestyle": (0, (1, 1.35)), "open": True},
    "1SC": {"color": "#9E6C19", "marker": "^", "linestyle": (0, (3.5, 1.25, 1, 1.25))},
    "CoT_N": {"color": "#1264BC", "marker": "*", "linestyle": (0, (5.2, 2.4))},
    OURS: {"color": "#C00000", "marker": "s", "linestyle": "-"},
}


def read_complete_run(dataset_dir, run_id, expected_count):
    path = dataset_dir / "runs" / run_id / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    requested = report["requested_dialog_ids"]
    completed = report["common_complete_dialog_ids"]
    if (report["state"] != "complete" or report["run_id"] != run_id
            or len(requested) != expected_count or len(set(requested)) != expected_count
            or completed != requested):
        raise ValueError(f"{path}: expected a complete evaluation of {expected_count} dialogues")
    return report


def top_k_scores(report, model_id, framework, expected_count):
    units = [unit for unit in report["units"] if (
        unit["framework"], unit["model"], unit["input_condition"]
    ) == (framework, model_id, "A-only")]
    source = f"{report['run_id']} / {model_id} / {framework}"
    if len(units) != 1:
        raise ValueError(f"{source}: expected exactly one evaluation unit")
    summaries = units[0]["top_k"]
    values = {metric: [] for metric in METRICS}
    for k in TOP_K:
        record = summaries[str(k)]
        raw, grounded, weighted = (record[field] for field in
                                   ("n_raw", "n_evidence_eligible", "weighted_total"))
        if record["d"] != expected_count or not (0 < raw <= k * expected_count and 0 <= grounded <= raw):
            raise ValueError(f"{source}: inconsistent counts for Top {k}")
        gr = Fraction(100 * grounded, raw)
        vwy = Fraction(weighted, expected_count)
        if not (math.isclose(float(gr) / 100, record["evidence_eligible_rate"], rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(float(vwy), record["vwy"], rel_tol=0.0, abs_tol=1e-12)):
            raise ValueError(f"{source}: mismatched GR or VWY for Top {k}")
        values["GR (%)"].append(gr)
        values["VWY"].append(vwy)
    return values


def load_curves(eval_root):
    curves = {}
    dataset_ids = {}
    for model, model_id in MODEL_IDS.items():
        by_method = {method: [] for method in STYLES}
        for dataset, n in DATASETS.items():
            if model == "Qwen":
                baselines = read_complete_run(eval_root / f"{dataset}_qwen", QWEN_AGGREGATES[dataset], n)
                adduce, adduce_framework = baselines, "prism_v8.1"
            else:
                directory = eval_root / f"{dataset}_deepseek_1214"
                baselines = read_complete_run(directory, DEEPSEEK_BASELINES[dataset], n)
                variant, run, adduce_framework = DEEPSEEK_ADDUCE[dataset]
                adduce = read_complete_run(directory.with_name(f"{directory.name}_{variant}"), run, n)

            ids = set(baselines["common_complete_dialog_ids"])
            if ids != set(adduce["common_complete_dialog_ids"]) or ids != dataset_ids.setdefault(dataset, ids):
                raise ValueError(f"{dataset} / {model}: methods and models must use the same dialogues")
            archive = eval_root / (dataset + ("_qwen" if model == "Qwen" else "_deepseek_1214"))
            extended = read_complete_run(archive, COT_N_RUNS[model][dataset], n)
            assert extended["requested_dialog_ids"] == baselines["requested_dialog_ids"]
            for method, framework in FRAMEWORKS.items():
                original = top_k_scores(baselines, model_id, framework, n)
                assert top_k_scores(extended, model_id, framework, n) == original
                by_method[method].append(original)
            by_method["CoT_N"].append(top_k_scores(extended, model_id, "single_agent_cot_N", n))
            by_method[OURS].append(top_k_scores(adduce, model_id, adduce_framework, n))
        curves[model] = {
            method: {
                metric: [float(mean(items)) for items in zip(*(data[metric] for data in cohorts))]
                for metric in METRICS
            }
            for method, cohorts in by_method.items()
        }
    return curves


def draw_figure(curves):
    fonts = {item.name for item in font_manager.fontManager.ttflist}
    family = next((name for name in ("Arial", "Liberation Sans", "STIXGeneral") if name in fonts), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family, "font.size": 8.0, "font.weight": "bold",
        "text.color": "#20262C", "axes.labelcolor": "#20262C",
        "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.facecolor": "white", "axes.linewidth": 0.7, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": "#20262C", "ytick.color": "#20262C",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(3.25, 2.47))
    left, right = 0.161, 0.973
    fig.subplots_adjust(left=left, right=right, bottom=0.152, top=0.801, wspace=0.205, hspace=0.22)

    # Plot hollow markers last among the baselines so nearly coincident points remain readable.
    draw_order = ("CoT", "1SC", "Direct", "AutoProfiler", OURS)
    handles = {}
    for col, model in enumerate(MODEL_IDS):
        axes[0, col].set_title("DS" if model == "DeepSeek" else model, fontsize=9.6, pad=3.2)
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            for method in draw_order:
                style = STYLES[method]
                line, = ax.plot(
                    TOP_K, curves[model][method][metric], label=method,
                    color=style["color"], linestyle=style["linestyle"], marker=style["marker"],
                    linewidth=1.25 if method == OURS else 0.91,
                    markersize=3.6 if method == OURS else 3.3,
                    markerfacecolor="none" if style.get("open") else style["color"],
                    markeredgewidth=0.75 if style.get("open") else 0.4,
                    zorder=4 if method == OURS else 3,
                )
                handles.setdefault(method, line)
            style = STYLES["CoT_N"]
            handles["CoT_N"], = ax.plot(
                TOP_K, curves[model]["CoT_N"][metric], label="CoT_N", **style,
                linewidth=1.02, markersize=4.8, markeredgecolor="white", markeredgewidth=0.23, zorder=3.5)
            assert len(ax.lines) == len(STYLES) == 6
            assert all(tuple(line.get_ydata()) == tuple(curves[model][line.get_label()][metric])
                       for line in ax.lines)
            ax.set_xlim(0.65, 5.35)
            ax.set_xticks(TOP_K)
            ax.tick_params(axis="both", length=2.5, width=0.65, pad=2.1, labelsize=7.7)
            if row == 0:
                ax.set(ylim=(35, 103), yticks=(40, 60, 80, 100))
            else:
                ax.set(ylim=(0, 5), yticks=(0, 1, 2, 3, 4, 5))

    for ax, metric in zip(axes[:, 0], METRICS):
        ax.set_ylabel(metric, fontsize=8.9, labelpad=3.3)
    fig.align_ylabels(axes[:, 0])
    fig.text((left + right) / 2, 0.034, "Top-K", ha="center", fontsize=8.9)

    # Matplotlib fills the two rows column by column.
    names = (OURS, "AutoProfiler", "Direct", "CoT_N", "CoT", "1SC")
    assert set(names) == handles.keys() == STYLES.keys()
    fig.legend(handles=[handles[m] for m in names], ncols=3, loc="upper left",
               bbox_to_anchor=(0.048, 0.99, 0.904, 0), mode="expand", frameon=False,
               fontsize=7.9, borderaxespad=0, borderpad=0.12, handlelength=1.65,
               handletextpad=0.45, columnspacing=0.8, labelspacing=0.25)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, default=EVAL_ROOT, help="Directory containing the archived runs.")
    parser.add_argument("--output-dir", type=Path, default=HERE, help="Directory for the PDF and PNG.")
    args = parser.parse_args()
    try:
        curves = load_curves(args.eval_root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    figure = draw_figure(curves)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf, png = (args.output_dir / f"topk_tradeoff.{suffix}" for suffix in ("pdf", "png"))
    # Measure the painted area once so both formats exclude the legend's internal padding.
    figure.set_dpi(450)
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba())
    rows, cols = np.nonzero((rgba[:, :, :3] != 255).any(axis=2))
    left, right = cols.min(), cols.max() + 1
    top, bottom = rows.min(), rows.max() + 1
    plt.imsave(png, rgba[top:bottom, left:right].copy(), dpi=figure.dpi)

    # PDF coordinates start at the bottom left. Keep the original vector artwork.
    height = rgba.shape[0]
    bounds = Bbox.from_extents(left, height - bottom, right, height - top)
    figure.savefig(pdf, bbox_inches=bounds.transformed(figure.dpi_scale_trans.inverted()),
                   metadata={"Title": "Top-K GR and VWY with CoT_N", "CreationDate": None})
    plt.close(figure)
    print(pdf.resolve())
    print(png.resolve())


if __name__ == "__main__":
    main()
