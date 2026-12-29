# ACL 2027 匿名审稿稿件

本目录是独立的 LaTeX 项目。将目录内的文件和子目录一起打包，保持 `main.tex` 在 ZIP 根目录，按 [Overleaf 项目上传说明](https://docs.overleaf.com/managing-projects-and-files/uploading-a-project) 导入即可。主文件选 `main.tex`，编译器选 **pdfLaTeX**。文献使用 BibTeX。

在 VS Code 的 LaTeX Workshop 中，打开 `main.tex`，按 `Ctrl+Alt+B` 构建。文件头指定 latexmk，它会调用 pdfLaTeX 和 BibTeX，并在引用或审稿行号变化时自动重编。首次构建请等到所有轮次完成。单独运行一次 pdfLaTeX 不会生成文献表。

也可以在本目录使用完整的 TeX Live 运行

```sh
latexmk -pdf main.tex
```

正文和附录共用 `custom.bib`。附录入口为 `appendix.tex`。`figures/` 和 `supplement/` 保留原稿全部图件、表格片段与提示词，包括当前未引用的材料。编译不需要上级目录、实验数据、生成脚本、系统字体或联网。

## 模板来源

[ACL 2027 主会征稿页](https://2027.aclweb.org/calls/main/) 要求遵循 [ARR 投稿规范](https://aclrollingreview.org/cfp)。其指定的 [ACL 官方仓库](https://github.com/acl-org/acl-style-files) 提供了 [模板 ZIP](https://github.com/acl-org/acl-style-files/archive/refs/heads/master.zip)。本项目使用 [固定版本 d5adc823](https://github.com/acl-org/acl-style-files/archive/d5adc823ff0f80f98c80405ca0ab66c68e684409.zip) 中的 `acl.sty` 和 `acl_natbib.bst`，两者均未修改。主文件按 `acl_latex.tex` 启用 11pt 和 `review` 模式。

| 官方文件 | SHA-256 |
| --- | --- |
| `acl.sty` | `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de` |
| `acl_natbib.bst` | `6fbb306202290f4b68e74ac1460a8b27398500cb6dfeb4492e74c457eae7cd1e` |

## 投稿前注意

本次仅转换英文原稿的排版，未删减正文。原稿的 `Limitations` 标题和段落仍在 `main.tex` 的注释中，PDF 保留原有的 `Impact Statement`。正式投稿前请按 [ARR 检查表](https://aclrollingreview.org/authorchecklist) 处理长文 8 页上限和必需的 `Limitations` 节。
