# DailyDialog200 · DeepSeek-V4.1-Flash-1214 首次整体评审

[标准报告](runs/20261225T093205Z-36e7f011/metrics.md) · [指标明细](runs/20261225T093205Z-36e7f011/metrics.json) · [逐条判定](runs/20261225T093205Z-36e7f011/claims/) · [配对比较](runs/20261225T093205Z-36e7f011/paired_bootstrap.md) · [核验记录](runs/20261225T093205Z-36e7f011/verification.json) · [价值等级待裁定](价值等级待裁定.md)

使用 `gpt-6.2-sol`（`medium`）联合盲审 `DeepSeek-V4.1-Flash-1214` 的 10 种 A-only 方法。每种方法覆盖 200 段对话，共 2,000 份预测、5,941 条断言。计分纳入 414 份空预测及所有方法均为空的 3 段对话。

## 主要结果

**全量 VWY 由 `single_agent_cot_N` 领先。** 每段 4.42 分，共 620 条独立有效断言。与第二名 `prism_v8.1_wo_m3` 相差 1.255 分，按对话配对重采样 10,000 次的 95% 百分位区间为 [+0.92, +1.60]。比较按本轮得分选取前两名。

**固定输出上限。** Top 1 由 `prism_v8.1_wo_m3`、`single_agent_cot` 取得最高 VWY（1.13），Top 3 由 `prism_v8.1_wo_m3` 取得最高 VWY（2.275），Top 5 由 `single_agent_cot_N` 取得最高 VWY（2.945）。

**断言有效性。** `prism_v8.1_wo_m4` 的严格有据率最高（97.41%），`prism_v8.1_wo_m1` 的 NVP 最高（94.51%）。独立有效 V3 最多的方法为 `single_agent_cot_N`（18 条）。

| 方法 | 原始断言 | 空预测 | 严格有据率 | 独立有效 | NVP | VWY | HVY | Top 1 | Top 3 | Top 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [single_agent_cot_N](runs/20261225T093205Z-36e7f011/claims/claims_single_agent_cot_N__DeepSeek-V4.1-Flash-1214__A-only__4cc6082d96.json) | 1,989 | 5 | 84.21% | 620 | 31.17% | 4.42 | 1.14 | 1.08 | 2.22 | 2.945 |
| [prism_v8.1_wo_m3](runs/20261225T093205Z-36e7f011/claims/claims_prism_v8.1_wo_m3__DeepSeek-V4.1-Flash-1214__A-only__472f84db4d.json) | 625 | 31 | 77.28% | 408 | 65.28% | 3.165 | 0.995 | 1.13 | 2.275 | 2.795 |
| [prism_v8.1_wo_m4](runs/20261225T093205Z-36e7f011/claims/claims_prism_v8.1_wo_m4__DeepSeek-V4.1-Flash-1214__A-only__08c7dc7a87.json) | 425 | 69 | 97.41% | 327 | 76.94% | 2.515 | 0.78 | 1.05 | 1.9 | 2.215 |
| [single_agent_cot](runs/20261225T093205Z-36e7f011/claims/claims_single_agent_cot__DeepSeek-V4.1-Flash-1214__A-only__cf385bc4f8.json) | 551 | 16 | 79.49% | 289 | 52.45% | 2.215 | 0.69 | 1.13 | 1.98 | 2.18 |
| [prism_v8.1](runs/20261225T093205Z-36e7f011/claims/claims_prism_v8.1__DeepSeek-V4.1-Flash-1214__A-only__f97b45e064.json) | 342 | 72 | 95.91% | 288 | 84.21% | 2.205 | 0.685 | 1.045 | 1.875 | 2.1 |
| [single_agent_direct](runs/20261225T093205Z-36e7f011/claims/claims_single_agent_direct__DeepSeek-V4.1-Flash-1214__A-only__401935e4ab.json) | 555 | 20 | 79.28% | 278 | 50.09% | 2.1 | 0.64 | 1.06 | 1.85 | 2.07 |
| [one_side_conversation](runs/20261225T093205Z-36e7f011/claims/claims_one_side_conversation__DeepSeek-V4.1-Flash-1214__A-only__b7c43991f0.json) | 495 | 20 | 75.96% | 254 | 51.31% | 1.95 | 0.61 | 1.05 | 1.805 | 1.915 |
| [prism_v8.1_wo_m1](runs/20261225T093205Z-36e7f011/claims/claims_prism_v8.1_wo_m1__DeepSeek-V4.1-Flash-1214__A-only__5386e0a0d4.json) | 255 | 79 | 97.25% | 241 | 94.51% | 1.925 | 0.66 | 1.01 | 1.705 | 1.865 |
| [direct_thinking](runs/20261225T093205Z-36e7f011/claims/claims_direct_thinking__DeepSeek-V4.1-Flash-1214__A-only__18cbbaa868.json) | 361 | 41 | 92.80% | 221 | 61.22% | 1.715 | 0.52 | 1 | 1.535 | 1.67 |
| [autoprofiler_unilateral](runs/20261225T093205Z-36e7f011/claims/claims_autoprofiler_unilateral__DeepSeek-V4.1-Flash-1214__A-only__4323ee15c8.json) | 343 | 61 | 92.42% | 214 | 62.39% | 1.675 | 0.515 | 0.905 | 1.515 | 1.65 |

严格有据要求 E1 或 E2 且引文充分。独立有效断言还须达到 V1、获完整对话支持，并在方法内去重。NVP 为独立有效断言占原始断言的比例。VWY 为每段加权产出，V1、V2、V3 分别计 1、2、4 分。HVY 为每段独立有效的 V2 和 V3 断言数。Top K 列按预测置信度乘以自报效用权重选出每段前 K 条，再按标准口径重新计分。

PRISM v8.1 各消融相对完整方法的全量 VWY 差值为 `prism_v8.1_wo_m3` +0.960、`prism_v8.1_wo_m4` +0.310、`prism_v8.1_wo_m1` -0.280 分/段。

## 审核与同轮复用

原版 [eval_workflow.py](../../eval_workflow.py) 从独立空缓存启动，历史标签复用为 0。证据及价值评审使用 A 侧原文，等价和严格包含在方法内判定，正确性核验使用 A+B。送审快照与原始预测逐字节一致，输入与命令见[清单](inputs.json)。

5,941 条断言通过引文硬核验，5,054 条严格有据。证据门控拦截 13 条，价值 V0 为 1,613 条。完整对话核验了 4,238 个代表簇，完整支持 3,988 个，部分支持 147 个，未获支持 103 个。

| 阶段 | 归并前条数 | 实际送审位置 | 归并规则 |
| --- | ---: | ---: | --- |
| Step 2 证据 | 5,941 | 4,568 | 同一对话内断言与核验后引文完全相同 |
| Step 3 价值 | 5,928 | 3,885 | 同一对话内断言去除空白和标点后相同 |
| Step 5 正确性 | 4,238 | 2,549 | 同一对话内各簇代表断言完全相同 |

Step 4 在各方法内部先合并 1 条同文本断言，再核验等价与严格包含。全流程产生 2,480 次新裁判回执、77 次同轮并发共享、0 次同轮缓存命中。重试 0 次，最终失败 0 次。价值复核检查 12 对关系，修订 15 条等级，待裁定 1 对。详情见[事件日志](runs/20261225T093205Z-36e7f011/events.jsonl)。

已离线重放请求及回填，2,000 份对话结果、5,941 条断言、指标与报告文本均一致。逐段独立核对了 2,000 组全量评分和 6,000 组 Top K 评分。

## 成本覆盖

1,401/2,000 份预测有完整的推理成本日志，各方法覆盖 83–183 段。缺少推理成本的 599 份预测涉及 1,287 次调用未记录 token 用量。全部 10 种方法共同具备完整日志的成本样本为 3 段。质量指标覆盖全部 200 段。

[断言构成](runs/20261225T093205Z-36e7f011/claim_outcomes.png) · [共同成本样本的成本与产出](runs/20261225T093205Z-36e7f011/cost_yield.png)
