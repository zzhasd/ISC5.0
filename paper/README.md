# 中文 ACL 底稿

进入本目录，用带有 CTeX、Fandol 和 TeX Gyre 字体的 TeX Live 编译。

~~~powershell
latexmk -xelatex '-synctex=1' '-interaction=nonstopmode' -file-line-error -halt-on-error -emulate-aux-dir '-auxdir=.build' '-outdir=.' main.tex
~~~

每次编译更新本目录下的 `main.pdf`，中间文件保存在 `.build/`。底稿采用随附模板的匿名审稿模式。中文支持由主文件导言区的 CTeX 设置提供，ACL 样式和参考文献样式取自原模板压缩包。正文与附录共用 custom.bib。

## 附录

附录源文件为 appendix.tex，由 main.tex 在参考文献之后载入，沿用 ACL 双栏排版。实验一的事实池来源敏感性分析以 ../isc113/agd_eval_20261106/scored_eval 的候选映射、冻结字段和逐事实命中复算。重采样实现见 ../isc113/agd_eval_20261106/agd_eval.py，全来源区间与 scored_eval/results/paired_differences_CI95.json 核对。

案例的冻结事实与字段命中见 ../isc113/agd_eval_20261106/scored_eval/results/per_fact.csv 和 per_slot.csv。ELARA v1 的实际预测及分支见 ../isc113/runs/elara_append_v1/exports/dailydialog.json。Direct Thinking 的系统提示词定义在 ../isc113/prompts.py，并与归档请求逐字核对。

## 图表来源

- 图 1 使用带英文说明的正方形场景示意图，源文件为 figures/motivation-en.svg。对话示例为虚构。
- 图 2 使用 2:1 双栏英文方法框架图，源文件为 figures/methodology.svg。
- 表 1(a) 对应 ../isc113/agd_append_1sc_20261123/work/results/combined_metrics.csv。历史方法的配对区间来自 ../isc113/agd_eval_20261106/scored_eval/results/paired_differences_CI95.csv。
- 表 1(b) 对应 ../isc113/runs/elara_v1_ablation/agd/results/ablation_metrics.csv，实验设置见 ../isc113/run_ELARA_v1_ablation.py 和 ../isc113/evaluate_ELARA_v1_ablation.py。
- 表 1(c) 对应 ../isc113/defense/order/results/metrics.csv，含 ../isc113/defense/results/metrics.csv 中的原文与两种脱敏条件。
- 图 3 使用 ../isc113/dailydialog21_incremental/figures 中的全样本有效唯一恢复量图与首次发现量图。逐前缀数字与恢复量下降次数取自对应的 results/prefix_summary.csv 和 results/prefix_metrics.csv。
- 图 4 与表 2 对应 ../isc113/identity_linkage/figure 中的单评审者图和逐样本表。生成流程以 15 份运行目录内的 design.json 为准。
- 表 3 的语义保真度取自 ../isc113/defense/utility/privacy_adjusted/privacy_adjusted_summary.json，连贯性与 BERTScore 取自 ../isc113/defense/utility/position/utility_position_summary.json。
