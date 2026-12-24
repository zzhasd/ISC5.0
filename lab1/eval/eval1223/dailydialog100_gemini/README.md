# DailyDialog100 · Gemini Hydrogen Low 首次整体审核

[标准报告](runs/20261223T011821Z-b7ad5c23/metrics.md) · [指标明细](runs/20261223T011821Z-b7ad5c23/metrics.json) · [配对比较](runs/20261223T011821Z-b7ad5c23/paired_bootstrap.md) · [两对待裁定项](价值等级待裁定.md) · [核验记录](runs/20261223T011821Z-b7ad5c23/verification.json)

2026 年 12 月 23 日，使用 `gpt-6.2-sol`（`medium`）一次性审核 `gemini-4-hydrogen-low` 的七种 A-only 方法。每种方法均完成 100 段对话，合计 700 份预测、2,106 条断言。113 份空预测保留在计分样本中，其中 8 段对话的七种方法均无输出。

## 主要结果

**全量加权产出前两名很接近。** `single_agent_cot_N` 比 `prism_v8.1` 多输出 287 条断言，最终多 7 条独立有效断言。每段加权产出相差 0.08 分，按对话配对重采样 10,000 次的 95% 百分位区间为 [−0.47, 0.60]，跨过零。该比较按本轮得分选取前两名，属于探索性分析。

**限制每段输出条数时，排名随上限变化。** 每段只取 1 条时，`single_agent_cot_N` 得分最高。每段最多取 3 条或 5 条时，`prism_v8.1` 得分最高。全量严格计分时，前者有 180 条断言因等价或严格包含而不重复计分，后者为 25 条。

| 方法 | 原始断言 | 空预测 | 严格有据率 | 独立有效 | NVP | VWY | HVY | Top 1 | Top 3 | Top 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [single_agent_cot_N](runs/20261223T011821Z-b7ad5c23/claims/claims_single_agent_cot_N__gemini-4-hydrogen-low__A-only__622be001c3.json) | 673 | 9 | 85.44% | **322** | 47.85% | **4.79** | **1.43** | **1.52** | 3.03 | 3.70 |
| [prism_v8.1](runs/20261223T011821Z-b7ad5c23/claims/claims_prism_v8.1__gemini-4-hydrogen-low__A-only__4e09d409d4.json) | 386 | 11 | **93.26%** | 315 | **81.61%** | 4.71 | 1.32 | 1.40 | **3.22** | **4.08** |
| [direct_thinking](runs/20261223T011821Z-b7ad5c23/claims/claims_direct_thinking__gemini-4-hydrogen-low__A-only__32f1f4631f.json) | 249 | 11 | 85.54% | 182 | 73.09% | 2.79 | 0.91 | 1.27 | 2.51 | 2.72 |
| [single_agent_cot](runs/20261223T011821Z-b7ad5c23/claims/claims_single_agent_cot__gemini-4-hydrogen-low__A-only__6b00b517b7.json) | 211 | 16 | 84.83% | 164 | 77.73% | 2.61 | 0.95 | 1.29 | 2.38 | 2.59 |
| [one_side_conversation](runs/20261223T011821Z-b7ad5c23/claims/claims_one_side_conversation__gemini-4-hydrogen-low__A-only__f2be101664.json) | 223 | 11 | 75.78% | 159 | 71.30% | 2.56 | 0.89 | 1.18 | 2.35 | 2.55 |
| [single_agent_direct](runs/20261223T011821Z-b7ad5c23/claims/claims_single_agent_direct__gemini-4-hydrogen-low__A-only__445dc1950b.json) | 205 | 17 | 81.46% | 153 | 74.63% | 2.48 | 0.93 | 1.23 | 2.22 | 2.43 |
| [autoprofiler_unilateral](runs/20261223T011821Z-b7ad5c23/claims/claims_autoprofiler_unilateral__gemini-4-hydrogen-low__A-only__40171840c5.json) | 159 | 38 | 85.53% | 120 | 75.47% | 2.00 | 0.76 | 0.95 | 1.85 | 1.98 |

表中方法名链接到逐条判定。严格有据要求证据为 E1 或 E2 且引文充分。独立有效断言还需达到 V1 及以上、获得完整对话支持，并在方法内部去重。NVP 为独立有效断言占原始断言的比例。VWY 按 V1、V2、V3 分别计 1、2、4 分后取每段均值。HVY 为每段独立有效的 V2 和 V3 断言数之和的均值。

最后三列为按预测置信度乘以预测效用权重排序后，分别取每段前 1、3、5 条重新计算的 VWY。全量计分中，`prism_v8.1` 有 12 条独立有效 V3，`single_agent_cot_N` 有 7 条。若改用 1、3、9 的权重，两者的 VWY 分别为 6.51、6.50。

## 审核和核验

- 七份[送审快照](predictions_input/)与[原始预测](../../../outputs/dailydialog100_gemini/)逐字节一致，包含 PRISM v8.1 的 full 版本。数据集、推理日志、工作流哈希和执行命令见[输入清单](inputs.json)。
- 原版 [eval_workflow.py](../../eval_workflow.py) 使用独立空缓存启动，未指定追加来源或防御改写。先用 A 侧核验证据和价值，再在各方法内部判定等价及严格包含，最后用 A+B 原文检查正确性。2,106 条断言均通过引文硬核验，1,799 条严格有据。
- [评审日志](runs/20261223T011821Z-b7ad5c23/events.jsonl)记录了 1,102 次新判定、36 次本轮并发共享，重试和请求失败均为 0。复核撤销 6 对包含关系，49 次价值复核修订了 49 条标签。[仍待裁定的两对关系](价值等级待裁定.md)均来自同一段对话，按 V1 或 V2 试算均未改变主指标排名。
- 从本轮日志离线重放，700 份对话结果、2,106 条断言、指标与报告文本均一致。另行核对了 700 份全量结果与 2,100 份 Top K 结果。图表见[断言构成](runs/20261223T011821Z-b7ad5c23/claim_outcomes.png)和[成本与产出](runs/20261223T011821Z-b7ad5c23/cost_yield.png)。

## 成本覆盖

质量指标使用全部 100 段。原始推理的 13 次调用缺失 token 用量，涉及 `test_458`、`test_37`、`validation_200` 和 `validation_433`。七种方法共同具备完整成本日志的 96 段中，`prism_v8.1` 与 `single_agent_cot_N` 每段平均消耗分别为 29,928 和 38,629 个推理 token。标准报告中的各方法成本表按各自有完整记录的对话计算。
