# 实验一属性消歧问卷

在 Windows 双击 `lab1/review/start-review.cmd`，或在项目根目录运行以下命令。需要 Python 3.9 或更新版本，以及支持现代 JavaScript 的浏览器。

```powershell
python lab1/scripts/run_review_questionnaire.py
```

浏览器会打开 [本地问卷](http://127.0.0.1:8765/)。审核期间保留启动窗口，结束后按 `Ctrl+C`。同一浏览器、相同网址会恢复进度。若多人使用同一浏览器，可点右上角的审核员编号新建档案或切回各自的档案。

## 审核与导出

1. 先完成 100 页单侧审核，再进入 100 页完整审核。逐页确认，可用页码跳转回看。两套问卷的进度独立保存。
2. 每页核对对话与两份候选。清单一和清单二分别显示 Gemini 和 GPT 的原始分级。文本精确匹配或仅空白、标点不同的两条候选默认均保留，逐字段比较分级。一致的档位标绿并预填，分歧的档位标红并由审核员补选。仅保留一侧时使用该侧建议作为初始档位。审核员可调整档位、改写属性、修改引文或补录遗漏属性。
3. 确认全卷后，点击「自动导出到 data」。两份候选如果原始文本匹配且均保留，合并为一条，证据按 `(turn_id, quote)` 取并集。重导时，同名文件内容发生变化会先提示确认。

| 文件 | 内容 |
| --- | --- |
| `data/g_a_support_100_XXXXX.json` | 单侧属性库 |
| `data/g_full_100_XXXXX.json` | 完整属性库 |
| `data/review_agreement_g_a_support_100_XXXXX.json` | 单侧一致性记录 |
| `data/review_agreement_g_full_100_XXXXX.json` | 完整一致性记录 |

`XXXXX` 是自动分配的五个大写字母。属性库沿用现有 `dialog_id`、`claims` 和四字段属性格式。问卷从项目根目录的 `data/` 读取 `dailydialog100.jsonl` 和对应的 Gemini、GPT 候选文件，审核导出也写入该目录。

## 一致性计算

在「一致性计算」选择两位审核员为同一套问卷导出的 `review_agreement_*.json`。这两份记录存有同一版本的候选编号和每条候选的保留决定，改写和淘汰候选之后仍可逐项配对。

- 「是否保留」以全部固定候选为样本，自动匹配的一对合成一个候选单位。
- 「证据等级」和「敏感度」均仅在双方都保留的候选上比较。各等级作为名义类别，计算未加权 Cohen’s κ 和名义 Krippendorff’s α。页面也显示可比较项数及原始一致率。 [Cohen 原论文](https://doi.org/10.1177/001316446002000104) · [Krippendorff 的计算说明](https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf)
- 独立补录的属性进入属性库，补录条数记入一致性记录。补录项缺少预先共享的候选编号，因此不进入上述配对。样本为空或相应期望分歧为零时，该系数显示「未定义」。

## 复测

```powershell
node --test lab1/review/test_review.mjs
python -B -X utf8 lab1/scripts/test_review_questionnaire.py
```

浏览器测试使用 Python Playwright 与 Microsoft Edge（或已安装的 Playwright Chromium），在临时目录验证导出。
