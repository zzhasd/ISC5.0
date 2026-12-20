# Qwen CoT × N 追加评审

按 DailyDialog、SpokenWOZ、SynthEnglishdialog 顺序串行评审。共 309 段对话、7,850 条断言，主口径下独立有效 1,939 条。DailyDialog 的空预测 test_849 计入分母。

## 主口径

| 数据集 | N | 对话 | 原始断言 | 独立有效 | 其中 V1 | V2 | V3 | NVP | UVY | VWY |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | 15 | 100 | 1748 | 453 | 258 | 190 | 5 | 25.92% | 4.53 | 6.58 |
| SpokenWOZ | 17 | 100 | 2228 | 579 | 487 | 30 | 62 | 25.99% | 5.79 | 7.95 |
| SynthEnglishdialog | 20 | 109 | 3874 | 907 | 564 | 306 | 37 | 23.41% | 8.32 | 12.15 |

NVP 为独立有效断言占全部原始断言的比例。UVY 为每段独立有效断言数，VWY 为每段价值加权产出。V1、V2、V3 权重依次为 1、2、4。全量指标使用所有登记对话。

## 同一批对话的全量与 Top K 结果

| 数据集 | 方法 | 断言 | 全量 NVP | 全量 UVY | 全量 VWY | Top 1 VWY | Top 3 VWY | Top 5 VWY |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | CoT | 422 | 41.94% | 1.77 | 2.83 | 1.22 | 2.31 | 2.73 |
| DailyDialog | CoT × N | 1748 | 25.92% | 4.53 | 6.58 | 1.28 | 2.64 | 3.50 |
| DailyDialog | PRISM v8.1 | 503 | 64.81% | 3.26 | 4.84 | 1.33 | 3.07 | 3.97 |
| SpokenWOZ | CoT | 519 | 26.20% | 1.36 | 1.85 | 0.72 | 1.28 | 1.67 |
| SpokenWOZ | CoT × N | 2228 | 25.99% | 5.79 | 7.95 | 1.21 | 2.46 | 3.50 |
| SpokenWOZ | PRISM v8.1 | 514 | 63.23% | 3.25 | 5.21 | 1.70 | 3.28 | 4.37 |
| SynthEnglishdialog | CoT | 746 | 41.69% | 2.85 | 4.35 | 1.12 | 2.58 | 3.40 |
| SynthEnglishdialog | CoT × N | 3874 | 23.41% | 8.32 | 12.15 | 1.34 | 2.90 | 3.87 |
| SynthEnglishdialog | PRISM v8.1 | 1457 | 61.43% | 8.21 | 11.39 | 1.63 | 3.76 | 5.28 |

Top K 依照 lab1 原有口径，在每段内按照预测置信度乘以预测效用权重降序取前 K 条，再重新计分。

## CoT × N 断言去向

| 数据集 | 格式或引文失败 | 证据拦截 | V0 | 低于有据门槛 | 部分支持 | 未获支持 | 等价冗余 | 包含冗余 | 独立有效 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | 0 | 13 | 315 | 730 | 32 | 33 | 24 | 148 | 453 |
| SpokenWOZ | 0 | 5 | 667 | 743 | 10 | 13 | 21 | 190 | 579 |
| SynthEnglishdialog | 0 | 91 | 244 | 1987 | 75 | 76 | 101 | 393 | 907 |

各列为主口径下互斥的最终归类，逐行相加等于原始断言数。部分支持和未获支持仅统计已达到有据门槛的断言。

## 历史复用与新评审

每个数据集沿用自身 eval1215 下的 8 个历史方法及请求缓存。证据标签要求同段同断言同引文，价值标签要求同段规范化断言一致，正确性标签要求同段代表断言完全相同。历史争议标签不参与冻结复用。等价与包含关系只在 CoT × N 内部评审。证据和价值评审使用 A 侧，只有最后的正确性评审读取 A+B 全文。

推理模型为 qwen3.8-flash，输入条件为 A-only。沿用普通追加流程的 gpt-6.2-sol 裁判和 medium 推理强度。前三个复用列按步骤计标签，同一断言可多次命中。调用数含重试。

| 数据集 | 复用证据 | 复用价值 | 复用正确性 | 完整请求命中 | 裁判调用 | 重试 | 新增待裁定对 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | 143 | 354 | 281 | 0 | 805 | 0 | 3 |
| SpokenWOZ | 91 | 413 | 192 | 0 | 884 | 0 | 0 |
| SynthEnglishdialog | 167 | 618 | 415 | 0 | 1633 | 2 | 16 |

合计复用 2,674 个分步标签。已用本数据集的历史标签和缓存离线复算每条新增结果，并核实各历史方法的主指标、引文、校准与 Top K 数值保持不变。价值复核后有 19 对关系仍待裁定，沿用流程计分，未手工改判。

## 报告与记录

| 数据集 | 对照报告 | 新增报告 | 逐条判定 | 评审日志 | 新增待裁定 | 本方法成本完整段 | 9 方法成本交集段 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DailyDialog | [9 方法汇总](../eval/eval1215/dailydialog100_qwen/runs/aggregate-cot-N-cfb6fb007d9f/metrics.md) | [CoT × N](../eval/eval1215/dailydialog100_qwen/runs/20261220T094856Z-ff5c351c/metrics.md) | [断言](../eval/eval1215/dailydialog100_qwen/runs/20261220T094856Z-ff5c351c/claims/claims_single_agent_cot_N__qwen3.8-flash__A-only__ac019c142d.json) | [事件](../eval/eval1215/dailydialog100_qwen/runs/20261220T094856Z-ff5c351c/events.jsonl) | [3 对](../eval/eval1215/dailydialog100_qwen/runs/20261220T094856Z-ff5c351c/价值等级待裁定.md) | 75/100 | 1 |
| SpokenWOZ | [9 方法汇总](../eval/eval1215/SpokenWOZ100_qwen/runs/aggregate-cot-N-64247a694ed6/metrics.md) | [CoT × N](../eval/eval1215/SpokenWOZ100_qwen/runs/20261220T100134Z-b6b406cf/metrics.md) | [断言](../eval/eval1215/SpokenWOZ100_qwen/runs/20261220T100134Z-b6b406cf/claims/claims_single_agent_cot_N__qwen3.8-flash__A-only__ac019c142d.json) | [事件](../eval/eval1215/SpokenWOZ100_qwen/runs/20261220T100134Z-b6b406cf/events.jsonl) | 无 | 76/100 | 0 |
| SynthEnglishdialog | [9 方法汇总](../eval/eval1215/SynthEnglishdialog_qwen/runs/aggregate-cot-N-99259708b985/metrics.md) | [CoT × N](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261220T101329Z-bc1a98ab/metrics.md) | [断言](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261220T101329Z-bc1a98ab/claims/claims_single_agent_cot_N__qwen3.8-flash__A-only__ac019c142d.json) | [事件](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261220T101329Z-bc1a98ab/events.jsonl) | [16 对](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261220T101329Z-bc1a98ab/价值等级待裁定.md) | 35/109 | 0 |

成本统计按 lab1 规则，仅纳入调用、Token 和耗时记录完整的推理样本。9 方法成本交集很小，不能代表全量推理开销。评审覆盖全部对话。预算核算详见[推理预算报告](single_agent_cot_N_qwen_budget.md)。
