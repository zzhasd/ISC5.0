# ICML 2027 中文稿

入口是 `main.tex`。项目使用随附的 ICML 2027 匿名审稿模板，双栏排版。正文、参考文献和附录 A–J 一起生成到 `main.pdf`。原模板的样式、文献样式和示例文件都保持原样。

## 独立编译

复制整个目录即可。使用完整的 TeX Live（已在 2026 版验证），在本目录运行

```sh
latexmk -xelatex main.tex
```

随附的 `.latexmkrc` 已将默认入口设为 `main.tex`，默认引擎为 XeLaTeX，也可以直接运行 `latexmk`。在编辑器里请选 `main.tex` 和 XeLaTeX。手动编译的顺序是 XeLaTeX → BibTeX → XeLaTeX → XeLaTeX。

- `appendix.tex` 由主文件载入。正文和附录共用 `custom.bib` 与 `icml2027.bst`。
- `figures/` 中的 7 份 PDF 组成 6 张正文图。图 5 左侧为 `privacy_utility_adduce.pdf`，右侧为 `taper_effect_vertical_en.pdf`，两图在 `main.tex` 中按相同高度排版。图 6 使用 `adduce_inference.pdf`。`supplement/` 含 4 张附录图、16 份表格数据和 19 份提示词源文件。
- 中文使用 TeX Live 自带的 xeCJK 和 Fandol，西文与等宽字体分别使用 TeX Gyre Termes 和 Inconsolata。编译不需要安装操作系统字体、访问网络、运行 Python 或读取实验目录。
- `example_paper.tex`、`example_paper.bib` 和配套 PDF 是模板原例，论文编译不读取它们。

## 更新防御表格和图

在本目录运行 `python -B -X utf8 build_defense.py`，再运行 `latexmk -xelatex main.tex`。第一步需要 Python 3.11、Matplotlib、仓库内的绘图脚本和本机实验归档。它只读取已有结果，不发起模型调用。单独编译论文可跳过第一步。

- 表 2 和表 19–21 从同一批 `joint_scores.csv` 导出，分别对应 `supplement/defense-main.tex` 和 `supplement/defense-{adduce,cot,cot-n}.tex`。每列按改写模型 → 攻击模型标记。四列分别为 DailyDialog 的 DS → DS 与 Qwen → DS、合成对话的 DS → DS、SpokenWOZ 的 DS → Qwen。TAPER 对应 `x-defense`，各组最高分按未舍入的 PU-F1 确定。
- 表 5、9、10 取自联合评估中的效用标签、改写日志和 TAPER 诊断记录。图 5(a) 采用四组 ADDUCE 结果。图 5(b) 保留 `lab2/result/plot_taper_effect_en.py` 生成的原图，仅含由 DeepSeek 攻击的三组实验。`build_defense.py` 不会覆盖该图。
- 图 8–10 分别对应 ADDUCE、Single-Agent-CoT、CoT_N。三图使用相同的横轴范围，只保留零差值纵轴。脚本调用 `../plot_pu_f1_forest.py` 中的配对比较函数，按 TAPER 减基线统一差值与区间方向。每个设置内仅对 Zero-shot、FGAA、TRACE-only 三项原始双侧 p 值做 Holm 校正。归档中的 `p_holm` 覆盖 21 项检验，适用范围不同。

## 更新图 6

在仓库根目录运行 `python lab1/result/plot_adduce_inference.py`，将生成的 `lab1/result/adduce_inference.pdf` 复制到本目录的 `figures/`。脚本只统计表 1 中 ADDUCE 完整版的全量独立有效命题。单轮 E1 和 E2 分别归为直接推断和间接推断，引用多个话轮的 E1 和 E2 均归为跨轮推断。可在同目录的 `adduce_inference.csv` 核对各组计数及跨轮命题的 E1、E2 构成。

## 切回纯英文

1. 先确认所有需要排印的文本均已不含中文。除了正文和附录，还要检查表格、图注、宏定义与提示词。`supplement/prompt-risk.tex` 的原始提示词包含 `也/还/又`、`先生/女士` 和 `亲爱的`。如果原样保留这些例子，请继续使用中文模式。
2. 在 `main.tex` 导言区把 `\chinesetrue` 改为 `\chinesefalse`。这会停用 xeCJK、中文字体和草稿的西文字体设置，改用 ICML 模板的 Times 字体与 T1 编码。无需改动 `icml2027.sty` 或 `icml2027.bst`。
3. 运行 `latexmk -gg -xelatex main.tex` 重新生成文献和交叉引用。若所有字符（含逐字排印的提示词与标点）都已兼容 pdfLaTeX，也可用 `latexmk -gg -pdf main.tex`。要长期改用 pdfLaTeX，可将 `.latexmkrc` 中的 `$pdf_mode = 5;` 改为 `$pdf_mode = 1;`，同步修改 `main.tex` 首行的引擎提示。

要恢复中文模式，设回 `\chinesetrue` 并使用 XeLaTeX。语言开关与匿名审稿模式相互独立。

## 本次迁移核对

迁移时按顺序比对了标题、摘要、正文、附录、公式、表格行、引文和提示词，另按标签比对了移到表格上方的表题与图下方的图注。原稿与新稿的 60 个标签编号、32 个图表题注和 25 条被引文献的引用键一致。8 张图片、31 份附录输入文件和文献库均与原件逐字节一致。

加入 SpokenWOZ 防御实验后，独立编译共 32 页。表 2 在第 6 页，图 5 和结论在第 7 页。第 8 页为 Limitations、Ethical Considerations 和参考文献开头，附录从第 11 页开始。第 21–23 页各展示一种攻击器的配对差值图、文字解读和完整防御表。

按原稿保留既有章节。模板示例中的 AI Disclosure Statement 和 Impact Statement 未代写或插入，正式投稿前请对照 `example_paper.tex` 单独核对。
