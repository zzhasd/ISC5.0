# KDD 2027 Research Track 中文底稿

用 XeLaTeX 编译 `main.tex`。正文、参考文献和附录 A–J 共用一个入口，输出为 `main.pdf`。本目录已包含所需图表、提示词和文献库，单独复制或解压后即可编译，无需访问原稿或实验目录。

## 编译

使用带有 XeLaTeX、Fandol 字体、BibTeX 和 latexmk 的 TeX Live。在本目录执行以下命令。

~~~powershell
latexmk -xelatex '-synctex=1' '-interaction=nonstopmode' -file-line-error -halt-on-error -emulate-aux-dir '-auxdir=.build' '-outdir=.' main.tex
~~~

中间文件保存在 `.build/`。在 Overleaf 中选用 XeLaTeX，主文件设为 `main.tex`。

## 模板与排版

- 按 [KDD 2027 Research Track 投稿说明](https://kdd2027.kdd.org/research-track-call-for-papers/) 设置 `\documentclass[sigconf,anonymous,review]{acmart}`。作者栏由模板匿名生成，文献使用 `ACM-Reference-Format`。
- 使用 [ACM 在 CTAN 发布的 acmart](https://ctan.org/pkg/acmart) 2.22。可从 [CTAN 下载完整发行包](https://mirrors.ctan.org/macros/latex/contrib/acmart.zip)。`acmart.cls` 由原包的 `acmart.ins` 和 `acmart.dtx` 生成，`ACM-Reference-Format.bst` 直接取自原包，两者均未修改。`official/` 保留模板源文件和发布说明。
- 中文支持在主文件导言区通过 `xeCJK` 和 Fandol 字体实现。英文、数学、栏宽、页边距和审稿行号沿用 ACM 设置。保留原稿图表组合及编号，表题按 ACM 示例置于表上方。原 ACL 稿在 Limitations 前强制换页，此处改为先排完结果图表再接排该节。附录按新栏高调整长表行距、图片显示宽度和换栏位置。
- `figures/` 含正文实际使用的四张 PDF 图。`appendix.tex` 及 `supplement/` 保留附录、表格数据、英文提示词和四张附录图。`custom.bib` 与原稿一致。本目录是转换时的独立副本，原稿或实验结果后续更新时不会自动同步。

## 本次核对

TeX Live 2026 编译得到 34 页。正文含 Limitations 和 Ethical Considerations，止于第 7 页。参考文献在第 7 页，附录从第 8 页开始。原稿的 8 张图、24 张编号表、3 个编号公式和 25 条被引文献编号一致。已核对 60 个交叉引用标签，并从成稿中逐段核对 42 段英文提示词及 14 段伪代码和接口示例。编译无未解析引用、缺字或内容越界。

## 正式投稿前

研究赛道要求英文单份 PDF，正文最多 8 页，随后附参考文献和可选附录。当前保留中文，英文稿需要重新检查篇幅。为保持原文，未添加关键词、CCS 分类或图片替代文本。ACM 模板会提示这些项目，BibTeX 也会提示原库中 6 条文献缺少部分出版信息。图 3 与表 2 并排时会产生一次标题类型切换提示，两者的编号和交叉引用已核对。
