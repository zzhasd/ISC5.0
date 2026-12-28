# ICML 2027 中文稿

入口是 `main.tex`。项目使用随附的 ICML 2027 匿名审稿模板，双栏排版。正文、参考文献和附录 A–J 一起生成到 `main.pdf`。原模板的样式、文献样式和示例文件都保持原样。

## 独立编译

复制整个目录即可。使用完整的 TeX Live（已在 2026 版验证），在本目录运行

```sh
latexmk -xelatex main.tex
```

随附的 `.latexmkrc` 已将默认入口设为 `main.tex`，默认引擎为 XeLaTeX，也可以直接运行 `latexmk`。在编辑器里请选 `main.tex` 和 XeLaTeX。手动编译的顺序是 XeLaTeX → BibTeX → XeLaTeX → XeLaTeX。

- `appendix.tex` 由主文件载入。正文和附录共用 `custom.bib` 与 `icml2027.bst`。
- 当前正文引用 `figures/` 中的 6 份 PDF，组成 5 张图。图 5 左侧为 `privacy_utility_adduce.pdf`，右侧为 `taper_effect_vertical_en.pdf`，两图在 `main.tex` 中按相同高度排版。`adduce_inference.pdf` 暂未引用。`supplement/` 含 4 张附录图、17 份表格数据和 19 份提示词源文件。
- 中文使用 TeX Live 自带的 xeCJK 和 Fandol，西文与等宽字体分别使用 TeX Gyre Termes 和 Inconsolata。编译不需要安装操作系统字体、访问网络、运行 Python 或读取实验目录。
- `example_paper.tex`、`example_paper.bib` 和配套 PDF 是模板原例，论文编译不读取它们。

## 重新导出图后检查字体

现有图件已处理，日常编译可跳过这一步。重新生成或替换图件后，在本目录运行 `python -B prepare_figure_fonts.py`，再编译论文。脚本使用 fontTools、pypdf 6.9 和 Poppler，将本文图中的 Identity-H TrueType 字体子集转为嵌入式 Type 1C，核对图中文字，并将转换前的图备份到 `.build/before-type1/`。新增图件时请同步更新脚本中的 `FIGURES`。

编译后运行 `pdffonts main.pdf`。检查每行的 `type` 为 `Type 1` 或 `Type 1C`，且 `emb` 为 `yes`。

## 更新攻击表格和图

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

## 更新防御表格和图

在本目录依次运行 `python -B -X utf8 build_defense.py`、`python -B prepare_figure_fonts.py` 和 `latexmk -xelatex main.tex`。第一步需要 Python 3.11、Matplotlib、仓库内的绘图脚本和本机实验归档。它只读取已有结果，不发起模型调用。单独编译论文可跳过前两步。

- 表 2 和表 20–22 从同一批 `joint_scores.csv` 导出，分别对应 `supplement/defense-main.tex` 和 `supplement/defense-{adduce,cot,cot-n}.tex`。每列按改写模型 → 攻击模型标记。四列分别为 DailyDialog 的 DS → DS 与 Qwen → DS、SynthDialog 的 DS → DS、SpokenWOZ 的 DS → Qwen。TAPER 对应 `x-defense`，各组最高分按未舍入的 PU-F1 确定。
- 表 5、9、10 取自联合评估中的效用标签、改写日志和 TAPER 诊断记录。图 5(a) 采用四组 ADDUCE 结果。图 5(b) 覆盖同一批四组设置下的三种攻击器。`build_defense.py` 核对攻击模型与各价值等级的命题数后调用 `lab2/result/plot_taper_effect_en.py` 绘图。数据集名后的括号标注攻击模型，图例中 TAPER 后的括号标注改写模型。
- 图 7–9 分别对应 ADDUCE、CoT、CoT_N。三图使用相同的横轴范围，只保留零差值纵轴。脚本调用 `../plot_pu_f1_forest.py` 中的配对比较函数，按 TAPER 减基线统一差值与区间方向。每个设置内仅对 Zero-shot、FGAA、TRACE 三项原始双侧 p 值做 Holm 校正。归档中的 `p_holm` 覆盖 21 项检验，适用范围不同。

## 切回纯英文

1. 先确认所有需要排印的文本均已不含中文。除了正文和附录，还要检查表格、图注、宏定义与提示词。`supplement/prompt-risk.tex` 的原始提示词包含 `也/还/又`、`先生/女士` 和 `亲爱的`。如果原样保留这些例子，请继续使用中文模式。
2. 在 `main.tex` 导言区把 `\chinesetrue` 改为 `\chinesefalse`。这会停用 xeCJK、中文字体和草稿的西文字体设置，改用 ICML 模板的 Times 字体与 T1 编码。无需改动 `icml2027.sty` 或 `icml2027.bst`。
3. 运行 `latexmk -gg -xelatex main.tex` 重新生成文献和交叉引用。若所有字符（含逐字排印的提示词与标点）都已兼容 pdfLaTeX，也可用 `latexmk -gg -pdf main.tex`。要长期改用 pdfLaTeX，可将 `.latexmkrc` 中的 `$pdf_mode = 5;` 改为 `$pdf_mode = 1;`，同步修改 `main.tex` 首行的引擎提示。

要恢复中文模式，设回 `\chinesetrue` 并使用 XeLaTeX。语言开关与匿名审稿模式相互独立。

## 编译核对

表 1 和图 3 在第 6 页，图 4 和表 2 在第 7 页，图 5 在第 8 页。正文结论后依次为 Limitations、Ethical Considerations、参考文献和附录。附录 C.7 的表 18–19 报告权重与引文充分性分析。附录 D 的表 20–22 和图 7–9 分别展示三种攻击器下的防御结果及配对差值。

按原稿保留既有章节。模板示例中的 AI Disclosure Statement 和 Impact Statement 未代写或插入，正式投稿前请对照 `example_paper.tex` 单独核对。
