# DeepSeek CoT × N 追加评审

三个数据集共 309 段对话。6,380 条原始断言中，1,986 条在主口径下独立有效，合计 NVP 为 31.13%。三个数据集均已评完，历史 7 种方法的逐条判定和各项主指标保持不变。

## 主口径

| 数据集 | N | 对话 | 空预测 | 原始断言 | 独立有效 | V1 | V2 | V3 | NVP | UVY | VWY |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | 15 | 100 | 3 | 1,519 | 492 | 337 | 142 | 13 | 32.39% | 4.92 | 6.73 |
| SpokenWOZ | 17 | 100 | 2 | 1,788 | 453 | 365 | 17 | 71 | 25.34% | 4.53 | 6.83 |
| SynthEnglishdialog | 20 | 109 | 1 | 3,073 | 1,041 | 804 | 186 | 51 | 33.88% | 9.55 | 12.66 |
| 合计 | — | 309 | 6 | 6,380 | 1,986 | 1,506 | 345 | 135 | 31.13% | 6.43 | 8.85 |

NVP 是独立有效断言数占全部原始断言的比例。UVY 是每段对话的独立有效断言数。VWY 是每段对话的价值加权产出，V1、V2、V3 的权重依次为 1、2、4。合计行用总断言数或总对话数作分母。

计算每段产出时，分母包含 6 段空预测，分别为 DailyDialog 的 `validation_28`、`test_849`、`validation_556`，SpokenWOZ 的 `SNG1710`、`MUL1761` 和 SynthEnglishdialog 的 `CHN0275`。

## 同一批对话的全量和 Top K 对比

与单次 CoT 相比，CoT × N 在三个数据集上每段平均多得到 3.18、2.78、5.95 条独立有效断言，独立有效断言占比均下降。与 PRISM v8 相比，CoT × N 在三组的全量 VWY 均更高，取前 1 条或前 3 条时均更低。

| 数据集 | 方法 | 原始断言 | 全量 NVP | 全量 UVY | 全量 VWY | Top 1 VWY | Top 3 VWY | Top 5 VWY |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | CoT | 404 | 43.07% | 1.74 | 2.63 | 1.14 | 2.02 | 2.43 |
| DailyDialog | CoT × N | 1,519 | 32.39% | 4.92 | 6.73 | 1.18 | 2.52 | 3.41 |
| DailyDialog | PRISM v8 | 363 | 78.24% | 2.84 | 4.06 | 1.33 | 2.64 | 3.37 |
| SpokenWOZ | CoT | 486 | 36.01% | 1.75 | 2.25 | 0.92 | 1.77 | 2.09 |
| SpokenWOZ | CoT × N | 1,788 | 25.34% | 4.53 | 6.83 | 1.12 | 2.56 | 3.66 |
| SpokenWOZ | PRISM v8 | 356 | 76.12% | 2.71 | 4.38 | 1.95 | 3.42 | 4.00 |
| SynthEnglishdialog | CoT | 693 | 56.57% | 3.60 | 5.12 | 1.40 | 2.95 | 4.00 |
| SynthEnglishdialog | CoT × N | 3,073 | 33.88% | 9.55 | 12.66 | 1.62 | 3.31 | 4.48 |
| SynthEnglishdialog | PRISM v8 | 1,209 | 75.85% | 8.41 | 11.17 | 1.72 | 3.98 | 5.60 |

Top K 在每段对话内按预测置信度乘以预测效用权重排序，选取前 K 条后重新计分。全量结果保留全部原始断言。

## CoT × N 断言去向

| 数据集 | 格式或引文未通过 | 证据拦截 | V0 | 低于有据门槛 | 部分支持 | 未获支持 | 等价冗余 | 包含冗余 | 独立有效 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | 0 | 19 | 507 | 289 | 18 | 17 | 17 | 160 | 492 |
| SpokenWOZ | 0 | 9 | 857 | 269 | 6 | 6 | 15 | 173 | 453 |
| SynthEnglishdialog | 0 | 59 | 449 | 948 | 30 | 60 | 96 | 390 | 1,041 |

每条断言只计入一个类别。部分支持和未获支持仅统计已达到有据门槛的断言。

## 历史复用与新增评审

按 DailyDialog、SpokenWOZ、SynthEnglishdialog 的顺序串行追加。预测使用 DeepSeek-V4.1-Flash-1214 和 A-only 输入，裁判沿用 gpt-6.2-sol 和 medium 推理强度。每组只读取本组 eval1215 的 DeepSeek 1214 历史报告和请求缓存。

证据复用要求同一段对话、相同断言和相同引文。价值复用按同一段对话和规范化断言匹配，正确性复用要求同段代表断言的文本完全相同。历史争议标签不参与冻结复用。等价和严格包含关系在 CoT × N 内部判断。只有正确性评审使用 A+B 原文。

| 数据集 | 复用证据 | 复用价值 | 复用正确性 | 整批请求命中或共享 | 裁判调用 | 重试 | 新增待裁定对 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | 228 | 353 | 261 | 0 | 699 | 1 | 0 |
| SpokenWOZ | 206 | 408 | 223 | 0 | 709 | 0 | 0 |
| SynthEnglishdialog | 471 | 717 | 616 | 0 | 1,287 | 1 | 16 |

共复用 3,483 个分步标签，同一条断言可以在不同步骤命中。裁判调用 2,695 次，含 2 次重试。新增 16 对价值等级倒置仍待裁定，沿用工作流保留的等级计分。历史待裁定项未计入新增数。

已用各自的历史标签和本组请求缓存离线复现全部新增逐条判定，并重建裁判请求键。每组汇总的原方法主指标、部分支持口径、引文、校准、Top K 及各自成本覆盖均与原报告一致。

## 评审文件

| 数据集 | 追加后汇总 | 新增报告 | 逐条判定 | 日志 | 新增待裁定 | 追加前报告 |
| --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | [8 方法](../eval/eval1215/dailydialog100_deepseek_1214/runs/aggregate-cot-N-0eb8fbc00139/metrics.md) | [CoT × N](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261220T163709Z-6ed31563/metrics.md) | [逐条判定](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261220T163709Z-6ed31563/claims/claims_single_agent_cot_N__DeepSeek-V4.1-Flash-1214__A-only__4cc6082d96.json) | [事件记录](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261220T163709Z-6ed31563/events.jsonl) | 无 | [历史报告](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261216T124724Z-0c375ac0/metrics.md) |
| SpokenWOZ | [8 方法](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/aggregate-cot-N-d518993e349d/metrics.md) | [CoT × N](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261220T164739Z-d84d5e17/metrics.md) | [逐条判定](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261220T164739Z-d84d5e17/claims/claims_single_agent_cot_N__DeepSeek-V4.1-Flash-1214__A-only__4cc6082d96.json) | [事件记录](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261220T164739Z-d84d5e17/events.jsonl) | 无 | [历史报告](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261216T131814Z-cffb657f/metrics.md) |
| SynthEnglishdialog | [8 方法](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/aggregate-cot-N-bb9bb910e5fb/metrics.md) | [CoT × N](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261220T165702Z-8636df29/metrics.md) | [逐条判定](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261220T165702Z-8636df29/claims/claims_single_agent_cot_N__DeepSeek-V4.1-Flash-1214__A-only__4cc6082d96.json) | [事件记录](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261220T165702Z-8636df29/events.jsonl) | [16 对](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261220T165702Z-8636df29/价值等级待裁定.md) | [历史报告](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261217T105044Z-d02f2459/metrics.md) |

## 推理成本覆盖

| 数据集 | CoT × N 完整记录 | 8 方法成本交集段数 |
| --- | --- | --- |
| DailyDialog | 97/100 | 12 |
| SpokenWOZ | 86/100 | 2 |
| SynthEnglishdialog | 98/109 | 3 |

成本口径仅纳入请求、Token 和耗时记录完整的对话。个别请求未返回用量，因此成本交集只覆盖部分对话。主口径评审覆盖全部登记对话。
