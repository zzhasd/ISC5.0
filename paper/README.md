# 中文 ACL 底稿

进入本目录，用带有 CTeX、Fandol 和 TeX Gyre 字体的 TeX Live 编译。

~~~powershell
latexmk -xelatex '-synctex=1' '-interaction=nonstopmode' -file-line-error -halt-on-error -emulate-aux-dir '-auxdir=.build' '-outdir=.' main.tex
~~~

每次编译更新本目录下的 `main.pdf`，中间文件保存在 `.build/`。底稿采用随附模板的匿名审稿模式。中文支持由主文件导言区的 CTeX 设置提供，ACL 样式和参考文献样式取自原模板压缩包。正文与附录共用 custom.bib。

## 附录与离线导出

`main.tex` 在参考文献后载入 `appendix.tex`。正文、附录段落、伪代码和英文提示词均采用 ACL 双栏排版，宽表和图片跨栏。A–B 介绍评审规则、基线实现与计算预算，C–D 依次给出攻击和防御结果，E–F 介绍语料、案例与算法，G–J 给出各阶段指令。

编译使用 `supplement/` 中的 TeX 和 PDF 文件。若只改排版或说明，直接使用上面的命令。需要从本机归档更新数值或提示词时，在 `paper/` 运行下列命令。脚本依赖 Python 3.11 和 Matplotlib，仅做读取、核对、汇总和绘图。该步骤需要本地实验归档，其中有些目录未纳入 Git。

~~~powershell
python -B -X utf8 ../lab1/result/plot_topk_tradeoff.py
python -B -X utf8 ../lab1/result/plot_proposition_counts.py --refresh
python -B -X utf8 ../lab2/result/plot_privacy_utility.py
python -B -X utf8 build_appendix.py
~~~

- `supplement/attack-details.csv` 按数据集、模型、方法和输出上限保存 168 行结果。每行包括样本数、截断后的原始命题数及六项未按版面舍入的指标。
- `supplement/vwy.pdf` 取各数据集和模型内的最高基线 VWY 与 ADDUCE 逐组比较。
- `build_appendix.py` 调用 `plot_pu_f1_forest.py` 生成 ADDUCE 和 Single-Agent-CoT 的森林图（`supplement/intervals-adduce.pdf`、`supplement/intervals.pdf` 及同名 PNG）。也可单独运行 `python -B -X utf8 plot_pu_f1_forest.py`。
- 归档 `pairwise.csv` 的 `p_holm` 覆盖 7 种防御的 21 项两两比较。论文按攻击器、数据集和改写模型分组，每组只取 TAPER（归档名 `X-Defense`）与 Zero-shot、FGAA、TRACE-only 的 3 个原始 `p` 值，分别在各组内做 Holm 校正。两图沿用归档的配对差值和逐项 95% 百分位区间，方向统一为 TAPER 减基线。
- 正文的三张结果图依赖 `../lab1/result/topk_tradeoff.pdf`、`../lab2/result/privacy_utility_adduce.pdf` 和 `../lab1/result/proposition_counts_by_dataset.pdf`。堆叠图按数据集等权平均 V1–V3 的独立有效命题总数。两张示意图使用 `figures/figure1.pdf` 和 `figures/frameworkV5.pdf`。后者由 `../figures/frameworkV5/frameworkV5_editable.pptx` 导出并裁去白边。

## 归档对应关系

- 攻击批次依据 `../lab1/result/attack_main_audit.md`、`../lab1/result/plot_topk_tradeoff.py` 和正文消融表注释。脚本中 `RUNS` 依次列出 DeepSeek 基线、完整版、消融和 Qwen 合并报告。每批读取 `../lab1/eval/eval1215/*/runs/*/metrics.json` 的 `strict`、`top_k`、`include_partial` 和 `cost.own_coverage`。
- CoT_N 使用 `COT_RUNS` 中的六份追加报告，只取 `single_agent_cot_N`，DeepSeek 下的 ADDUCE 仍取论文原有的 v8.1 完整版。`supplement/budget.tex` 在同一模型与数据集内只取双方记录完整的相同对话，重试和 `utility` 均计入。正文用六组每段均值的等权平均。
- ADDUCE 采用 `../lab1/scripts/runners/prism_v8.1_ablation.py` 的 FULL，跳过原 1B 和 2。DailyDialog / DeepSeek 采用与 FULL 预测一致的历史标识 `prism_v8_wo_m2`，评分批次为 `20261218T001925Z-eeaa3b55`。正文 M1、M2、M3 分别对应消融目录后缀 `wo_m1`、`wo_m3`、`wo_m4`。实际调用另查 `../lab1/outputs/` 的运行日志。
- TAPER 对应 `../lab2/XDefense.py` 的 balanced 配置。防御只选择 `no-defense`、`zero-shot`、`fgaa`、`trace-only` 和 `x-defense`。按 `../lab2/result/plot_privacy_utility.py` 的三组设置读取 `../lab2/outputs/utility/` 中的 `*_joint/`（CoT）和 `*_joint_prismv8.1/`（ADDUCE）下的 `joint_scores.csv`、`pairwise.csv`、`metrics.json` 与 `privacy_index.json`，并在相应输出目录核对 `.run.json` 与 `.trace.json`。
- 两套评审流程均按各自目录的 `eval_prompt*`、`eval_workflow*` 和 `eval_caculate*` 脚本核对。生成指令取自 `../lab1/scripts/runners/` 与 `../lab2/XDefense.py`。共享段落在附录中只排印一次。
- 人工问卷的流程见 `../lab1/review/README.md`，本地 `../temp/review_agreement_g_*.json` 只用于核对问卷份数及候选规模。问卷没有给正文评审标签提供校准分数。
- 样本来自 `../data/` 的三份实验 JSONL。DailyDialog 主题按原始压缩包中的双边文本逐段匹配。SpokenWOZ 只统计本地可核对的 train 和 validation 目标。案例对应正文评分批次的 `claims/`、`strict.per_dialogue.counted_claims` 和改写日志。
