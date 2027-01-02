# ICML 2027 匿名审稿稿件

主文件为 `main.tex`。使用 TeX Live 2026，在本目录运行以下命令即可编译。

```sh
latexmk -pdf main.tex
```

默认编译器是 pdfLaTeX，参考文献由 BibTeX 生成。首次构建需等到文献和交叉引用全部更新。使用 Overleaf 时，上传 `icml2027-source.zip` 或将编译输入打包，使 `main.tex` 位于压缩包根目录。压缩包是本次转换时的快照，后续编辑以目录内源文件为准。

## 版式和内容

来源为 `../acl/main.pdf` 及与之匹配的源文件。编译无需访问 ACL 目录、实验数据或网络。

- 使用 [ICML 2027 作者指南](https://icml.cc/Conferences/2027/AuthorInstructions) 指定的[官方模板](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)。样式文件与官网版本一致，采用匿名双栏、US Letter 纸张和审稿行号。
- 第 1–8 页包含正文和 Limitations。第 8 页保留 Ethical Considerations 原文，将其置于 Impact Statement 下，原末段单独列为 AI Disclosure Statement。请作者按[官方 AI 披露政策](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)确认是否还需说明 AI 辅助产出的验证方式。
- 第 9–11 页为参考文献。使用与 ACL 稿相同的 `custom.bib`，由 `icml2027.bst` 生成 34 条参考文献。第 12–32 页为附录 A–F，入口为 `appendix.tex`。
- 全文含 9 幅图、22 张表、9 个编号公式。表题在表上方，图题在图下方。正文图使用可检索的嵌入式 Type 1C 字体。重新导出图件后，可用 `python -B prepare_figure_fonts.py` 处理字体并核对图中文字，编译后用 `pdffonts main.pdf` 检查字体嵌入情况。

## 旧版实验复现笔记

以下命令和编号对应转换前的 ICML 草稿。保留它们供追溯实验使用。运行旧脚本可能覆盖当前图件和表格，日常编译请使用上面的 latexmk 命令。

<details>
<summary>查看旧稿的图表生成方法</summary>

### 攻击表格和图

正文表 1、图 3–4 与附录 C 的主比较包括 Direct、CoT、CoT_N、AutoProfiler、1SC 五种攻击基线和 ADDUCE。三个数据集与两款模型共 36 组，原始命题 30,603 条，独立有效命题 12,180 条。显示名称与归档路径、算法标识分别维护。

在仓库根目录运行以下 PowerShell 命令。重新导出需要本机实验归档、Python 3.11、NumPy、Matplotlib、ReportLab 和 Poppler。脚本只读取已有评审结果。

```powershell
python -B -X utf8 paper/icml2027/build_attack.py
python -B -X utf8 figures/plot_eval_judge_calls_decoupled.py
python -B -X utf8 lab1/result/plot_topk_tradeoff.py
python -B -X utf8 lab1/result/plot_adduce_inference.py
Copy-Item -LiteralPath figures/eval_judge_calls/eval_judge_calls_decoupled.pdf,lab1/result/topk_tradeoff.pdf,lab1/result/adduce_inference.pdf -Destination paper/icml2027/figures/
python -B -X utf8 paper/icml2027/prepare_figure_fonts.py
```

- `build_attack.py` 调用 `../build_appendix.py` 中的归档读取与校验函数，复核表 1 的得分及粗体，更新表 3、12–16、18、22 和图 6。脚本还会打印附录 A.2 的汇总、C.1 的配对统计和 C.7 的 Partial 基线结果。表 19 写在 `appendix.tex` 中，可用 `../../lab1/result/citation_fairness/macro.csv` 的 `partial_*` 列复核。按模型分别取 ADDUCE 的值和上述五种基线的逐列最高值。
- 图 3 的方法数为 `J=6`。按表 13 的 Raw 除以各数据集的对话数，先取三个数据集的等权平均，再对六种方法求和。DeepSeek 与 Qwen 的每段命题总数估计分别为 45.42 和 52.44。脚本按未舍入均值估算调用量及降幅。
- 图 4 从各批次的 Top-1/3/5 结果计算 GR 和 VWY。备用图 `adduce_inference.pdf` 只统计 ADDUCE 全量独立有效命题。单轮 E1 和 E2 分别归为直接推断和间接推断，引用多个话轮的 E1 和 E2 均归为跨轮推断。可在 `lab1/result/adduce_inference.csv` 核对计数。

### 防御表格和图

在本目录依次运行 `python -B -X utf8 build_defense.py`、`python -B prepare_figure_fonts.py` 和 `latexmk -pdf main.tex`。第一步需要 Python 3.11、Matplotlib、仓库内的绘图脚本和本机实验归档。它只读取已有结果，不发起模型调用。单独编译论文可跳过前两步。

- 表 2 和表 20–22 从同一批 `joint_scores.csv` 导出，分别对应 `supplement/defense-main.tex` 和 `supplement/defense-{adduce,cot,cot-n}.tex`。每列按改写模型 → 攻击模型标记。四列分别为 DailyDialog 的 DS → DS 与 Qwen → DS、SynthDialog 的 DS → DS、SpokenWOZ 的 DS → Qwen。TAPER 对应 `x-defense`，各组最高分按未舍入的 PU-F1 确定。
- 表 5、9、10 取自联合评估中的效用标签、改写日志和 TAPER 诊断记录。图 5(a) 采用四组 ADDUCE 结果。图 5(b) 覆盖同一批四组设置下的三种攻击器。`build_defense.py` 核对攻击模型与各价值等级的命题数后调用 `lab2/result/plot_taper_effect_en.py` 绘图。数据集名后的括号标注攻击模型，图例中 TAPER 后的括号标注改写模型。
- 图 7–9 分别对应 ADDUCE、CoT、CoT_N。三图使用相同的横轴范围，只保留零差值纵轴。脚本调用 `../plot_pu_f1_forest.py` 中的配对比较函数，按 TAPER 减基线统一差值与区间方向。每个设置内仅对 Zero-shot、FGAA、TRACE 三项原始双侧 p 值做 Holm 校正。归档中的 `p_holm` 覆盖 21 项检验，适用范围不同。

</details>
