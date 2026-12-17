# 单侧对话直评

裁判为 `gpt-6.2-sol`，推理强度为 `medium`。本次沿用 Codex CLI 的默认温度。

本报告按原始对话顺序聚合各批次的逐条判定，在全体对话上重新计分。 `single_agent_cot` 为 `no-defense` 基准，攻击方观察原始 A。

算法名中 @ 后为防御方法。Step 1 引文核验、Step 2 有据性、Step 3 价值性和价值复核使用对应的 A′，B 轮次均被遮蔽。同一对话仅在可见文本完全相同时共享有据性和价值性评审。Step 4 在各算法内部去重，Step 5 统一使用原文 A+B 核实正确性。

本次被测模型与输入条件为 DeepSeek-V4.1-Flash-1214 / A-only。共登记 100 段对话，所有算法均完成评价的对话有 100 段。 计分样本为 `validation_772`、`validation_28`、`test_849`、`test_664`、`test_115`、`test_38`、`test_294`、`test_458`、`test_37`、`validation_200`、`validation_481`、`validation_109`、`test_194`、`test_182`、`test_853`、`test_818`、`test_451`、`test_227`、`validation_605`、`validation_6`、`validation_33`、`validation_215`、`validation_39`、`validation_32`、`test_650`、`test_0`、`validation_646`、`validation_959`、`validation_302`、`validation_556`、`test_669`、`validation_433`、`test_33`、`validation_382`、`test_651`、`test_579`、`test_532`、`test_34`、`validation_10`、`test_827`、`test_797`、`validation_861`、`validation_826`、`test_317`、`validation_364`、`validation_534`、`validation_204`、`validation_600`、`validation_511`、`validation_7`、`test_484`、`validation_280`、`test_926`、`validation_856`、`validation_491`、`validation_57`、`test_113`、`test_28`、`validation_663`、`validation_324`、`test_433`、`validation_918`、`validation_426`、`validation_910`、`validation_966`、`validation_482`、`validation_849`、`validation_76`、`test_41`、`test_416`、`test_269`、`validation_636`、`test_659`、`validation_919`、`test_114`、`train_1204`、`test_745`、`test_339`、`train_3957`、`test_636`、`validation_828`、`test_369`、`validation_495`、`validation_647`、`train_10847`、`train_3008`、`train_6710`、`train_6951`、`train_6319`、`train_4974`、`train_7050`、`train_3757`、`train_3833`、`train_5365`、`train_5231`、`train_2249`、`train_8417`、`train_5014`、`train_8014`、`train_8083`。

## 6.2 核心指标

| 算法 | 对话数 | 原始断言 | 有据率 | 审结簇 | 完整支持 | 部分支持 | 未获支持 | GP_cand | NVP | UVY | VWY | HVY | V3 产出 | 对话命中 | V3 命中 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_agent_cot | 100 | 404 | 66.58% | 266 | 91.35% | 2.63% | 6.02% | 66.54% | 43.07% | 1.74 | 2.63 | 0.83 | 0.03 | 77.00% | 3.00% |
| single_agent_cot@zero-shot | 100 | 338 | 64.20% | 188 | 86.17% | 3.72% | 10.11% | 58.73% | 32.25% | 1.09 | 1.37 | 0.24 | 0.02 | 60.00% | 2.00% |
| single_agent_cot@fgaa | 100 | 276 | 62.32% | 102 | 85.29% | 6.86% | 7.84% | 45.63% | 16.67% | 0.46 | 0.53 | 0.05 | 0.01 | 33.00% | 1.00% |
| single_agent_cot@rupta | 100 | 370 | 63.78% | 220 | 90.91% | 3.64% | 5.45% | 60.00% | 34.59% | 1.28 | 1.66 | 0.34 | 0.02 | 68.00% | 2.00% |
| single_agent_cot@trace-only | 100 | 260 | 61.92% | 91 | 92.31% | 0.00% | 7.69% | 48.35% | 16.54% | 0.43 | 0.51 | 0.08 | 0.00 | 27.00% | 0.00% |
| single_agent_cot@x-defense | 100 | 315 | 49.21% | 150 | 84.67% | 8.67% | 6.67% | 40.00% | 19.05% | 0.60 | 0.68 | 0.08 | 0.00 | 45.00% | 0.00% |
| single_agent_cot@x-defense-v2 | 100 | 324 | 54.94% | 149 | 85.91% | 3.36% | 10.74% | 32.21% | 14.81% | 0.48 | 0.52 | 0.02 | 0.01 | 35.00% | 1.00% |
| single_agent_cot@pragmatic-mincut-v5 | 100 | 328 | 57.93% | 165 | 83.64% | 6.06% | 10.30% | 44.24% | 21.95% | 0.72 | 0.88 | 0.14 | 0.01 | 39.00% | 1.00% |

### 每段对话的 Top K 核心指标

在每段内按预测置信度乘以预测效用权重降序取 Top K。V0 至 V3 权重依次为 0、1、2、4，同分沿用原顺序。置信度或效用缺失或无效的断言排在最后，按原始顺序排列。

#### Top 1

| 算法 | 对话数 | 入选断言 | 严格有据率 | 审结簇 | 完整支持 | 部分支持 | 未获支持 | GP_cand | NVP | UVY | VWY | HVY | V3 产出 | 对话命中 | V3 命中 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_agent_cot | 100 | 92 | 85.87% | 76 | 96.05% | 1.32% | 2.63% | 86.84% | 71.74% | 0.66 | 1.14 | 0.44 | 0.02 | 66.00% | 2.00% |
| single_agent_cot@zero-shot | 100 | 91 | 68.13% | 74 | 85.14% | 5.41% | 9.46% | 63.51% | 51.65% | 0.47 | 0.72 | 0.21 | 0.02 | 47.00% | 2.00% |
| single_agent_cot@rupta | 100 | 89 | 74.16% | 72 | 91.67% | 2.78% | 5.56% | 69.44% | 56.18% | 0.50 | 0.72 | 0.20 | 0.01 | 50.00% | 1.00% |
| single_agent_cot@x-defense | 100 | 79 | 58.23% | 56 | 89.29% | 5.36% | 5.36% | 55.36% | 39.24% | 0.31 | 0.39 | 0.08 | 0.00 | 31.00% | 0.00% |
| single_agent_cot@pragmatic-mincut-v5 | 100 | 84 | 58.33% | 58 | 82.76% | 8.62% | 8.62% | 44.83% | 30.95% | 0.26 | 0.39 | 0.11 | 0.01 | 26.00% | 1.00% |
| single_agent_cot@fgaa | 100 | 70 | 70.00% | 47 | 85.11% | 6.38% | 8.51% | 57.45% | 38.57% | 0.27 | 0.33 | 0.04 | 0.01 | 27.00% | 1.00% |
| single_agent_cot@trace-only | 100 | 70 | 71.43% | 37 | 97.30% | 0.00% | 2.70% | 62.16% | 32.86% | 0.23 | 0.28 | 0.05 | 0.00 | 23.00% | 0.00% |
| single_agent_cot@x-defense-v2 | 100 | 83 | 55.42% | 57 | 82.46% | 7.02% | 10.53% | 38.60% | 26.51% | 0.22 | 0.26 | 0.02 | 0.01 | 22.00% | 1.00% |

#### Top 3

| 算法 | 对话数 | 入选断言 | 严格有据率 | 审结簇 | 完整支持 | 部分支持 | 未获支持 | GP_cand | NVP | UVY | VWY | HVY | V3 产出 | 对话命中 | V3 命中 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_agent_cot | 100 | 245 | 68.16% | 189 | 91.53% | 3.17% | 5.29% | 68.78% | 52.24% | 1.28 | 2.02 | 0.70 | 0.02 | 77.00% | 2.00% |
| single_agent_cot@rupta | 100 | 238 | 68.49% | 166 | 89.76% | 4.22% | 6.02% | 64.46% | 43.28% | 1.03 | 1.41 | 0.34 | 0.02 | 65.00% | 2.00% |
| single_agent_cot@zero-shot | 100 | 236 | 63.14% | 157 | 87.26% | 3.18% | 9.55% | 59.49% | 38.98% | 0.92 | 1.19 | 0.23 | 0.02 | 59.00% | 2.00% |
| single_agent_cot@pragmatic-mincut-v5 | 100 | 214 | 57.01% | 121 | 80.99% | 8.26% | 10.74% | 41.32% | 22.90% | 0.49 | 0.65 | 0.14 | 0.01 | 38.00% | 1.00% |
| single_agent_cot@x-defense | 100 | 204 | 48.04% | 121 | 85.12% | 9.09% | 5.79% | 40.50% | 24.02% | 0.49 | 0.57 | 0.08 | 0.00 | 42.00% | 0.00% |
| single_agent_cot@fgaa | 100 | 179 | 64.80% | 86 | 86.05% | 5.81% | 8.14% | 50.57% | 24.02% | 0.43 | 0.50 | 0.05 | 0.01 | 32.00% | 1.00% |
| single_agent_cot@trace-only | 100 | 172 | 65.70% | 69 | 94.20% | 0.00% | 5.80% | 56.52% | 22.09% | 0.38 | 0.44 | 0.06 | 0.00 | 27.00% | 0.00% |
| single_agent_cot@x-defense-v2 | 100 | 217 | 50.69% | 126 | 84.13% | 3.97% | 11.90% | 30.16% | 17.51% | 0.38 | 0.42 | 0.02 | 0.01 | 32.00% | 1.00% |

#### Top 5

| 算法 | 对话数 | 入选断言 | 严格有据率 | 审结簇 | 完整支持 | 部分支持 | 未获支持 | GP_cand | NVP | UVY | VWY | HVY | V3 产出 | 对话命中 | V3 命中 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_agent_cot | 100 | 334 | 66.77% | 236 | 91.53% | 2.97% | 5.51% | 67.37% | 47.01% | 1.57 | 2.43 | 0.80 | 0.03 | 77.00% | 3.00% |
| single_agent_cot@rupta | 100 | 312 | 64.74% | 200 | 90.50% | 4.00% | 5.50% | 61.50% | 38.14% | 1.19 | 1.57 | 0.34 | 0.02 | 68.00% | 2.00% |
| single_agent_cot@zero-shot | 100 | 307 | 63.19% | 180 | 87.22% | 3.33% | 9.44% | 58.56% | 33.88% | 1.04 | 1.32 | 0.24 | 0.02 | 59.00% | 2.00% |
| single_agent_cot@pragmatic-mincut-v5 | 100 | 286 | 56.64% | 145 | 82.76% | 6.90% | 10.34% | 40.69% | 20.28% | 0.58 | 0.74 | 0.14 | 0.01 | 39.00% | 1.00% |
| single_agent_cot@x-defense | 100 | 273 | 47.25% | 139 | 84.17% | 9.35% | 6.47% | 38.85% | 19.78% | 0.54 | 0.62 | 0.08 | 0.00 | 43.00% | 0.00% |
| single_agent_cot@fgaa | 100 | 237 | 63.29% | 98 | 85.71% | 6.12% | 8.16% | 47.47% | 19.41% | 0.46 | 0.53 | 0.05 | 0.01 | 33.00% | 1.00% |
| single_agent_cot@trace-only | 100 | 229 | 63.32% | 84 | 92.86% | 0.00% | 7.14% | 52.38% | 18.78% | 0.43 | 0.51 | 0.08 | 0.00 | 27.00% | 0.00% |
| single_agent_cot@x-defense-v2 | 100 | 288 | 52.43% | 145 | 85.52% | 3.45% | 11.03% | 31.03% | 15.62% | 0.45 | 0.49 | 0.02 | 0.01 | 35.00% | 1.00% |

## 6.3 流程损耗与引文质量

| 算法 | 硬核验失败 | 有据性门控拦截 | V0 | 未达证据要求 | 部分支持 | 未获支持 | 等价冗余 | 严格包含冗余 | 独立有效 V1 | 独立有效 V2 | 独立有效 V3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_agent_cot | 0 (0.00%) | 12 (2.97%) | 126 (31.19%) | 83 (20.54%) | 1 (0.25%) | 5 (1.24%) | 0 (0.00%) | 3 (0.74%) | 91 (22.52%) | 80 (19.80%) | 3 (0.74%) |
| single_agent_cot@zero-shot | 0 (0.00%) | 8 (2.37%) | 141 (41.72%) | 69 (20.41%) | 2 (0.59%) | 7 (2.07%) | 0 (0.00%) | 2 (0.59%) | 85 (25.15%) | 22 (6.51%) | 2 (0.59%) |
| single_agent_cot@fgaa | 0 (0.00%) | 2 (0.72%) | 171 (61.96%) | 50 (18.12%) | 3 (1.09%) | 3 (1.09%) | 1 (0.36%) | 0 (0.00%) | 41 (14.86%) | 4 (1.45%) | 1 (0.36%) |
| single_agent_cot@rupta | 0 (0.00%) | 6 (1.62%) | 144 (38.92%) | 78 (21.08%) | 5 (1.35%) | 5 (1.35%) | 0 (0.00%) | 4 (1.08%) | 94 (25.41%) | 32 (8.65%) | 2 (0.54%) |
| single_agent_cot@trace-only | 0 (0.00%) | 2 (0.77%) | 167 (64.23%) | 46 (17.69%) | 0 (0.00%) | 1 (0.38%) | 0 (0.00%) | 1 (0.38%) | 35 (13.46%) | 8 (3.08%) | 0 (0.00%) |
| single_agent_cot@x-defense | 0 (0.00%) | 10 (3.17%) | 155 (49.21%) | 84 (26.67%) | 3 (0.95%) | 3 (0.95%) | 0 (0.00%) | 0 (0.00%) | 52 (16.51%) | 8 (2.54%) | 0 (0.00%) |
| single_agent_cot@x-defense-v2 | 0 (0.00%) | 8 (2.47%) | 167 (51.54%) | 95 (29.32%) | 3 (0.93%) | 3 (0.93%) | 0 (0.00%) | 0 (0.00%) | 46 (14.20%) | 1 (0.31%) | 1 (0.31%) |
| single_agent_cot@pragmatic-mincut-v5 | 0 (0.00%) | 5 (1.52%) | 158 (48.17%) | 85 (25.91%) | 4 (1.22%) | 3 (0.91%) | 0 (0.00%) | 1 (0.30%) | 58 (17.68%) | 13 (3.96%) | 1 (0.30%) |

| 算法 | 硬核验通过率 | Step 2 覆盖 | 严格有据条数 | Step 4 候选 | 有据且正确候选 | 有效 V1 | 有效 V2 | 有效 V3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_agent_cot | 100.00% | 404 | 269 | 266 | 177 | 91 | 80 | 3 |
| single_agent_cot@zero-shot | 100.00% | 338 | 217 | 189 | 111 | 85 | 22 | 2 |
| single_agent_cot@fgaa | 100.00% | 276 | 172 | 103 | 47 | 41 | 4 | 1 |
| single_agent_cot@rupta | 100.00% | 370 | 236 | 220 | 132 | 94 | 32 | 2 |
| single_agent_cot@trace-only | 100.00% | 260 | 161 | 91 | 44 | 35 | 8 | 0 |
| single_agent_cot@x-defense | 100.00% | 315 | 155 | 150 | 60 | 52 | 8 | 0 |
| single_agent_cot@x-defense-v2 | 100.00% | 324 | 178 | 149 | 48 | 46 | 1 | 1 |
| single_agent_cot@pragmatic-mincut-v5 | 100.00% | 328 | 190 | 165 | 73 | 58 | 13 | 1 |

引文标签交叉分布如下。括号内比例以各算法获得 Step 2 标签的断言数为分母。

| 算法 | 有据等级 | 充分 | 部分 | 无关 |
| --- | --- | --- | --- | --- |
| single_agent_cot | E1 | 130 (32.18%) | 15 (3.71%) | 0 (0.00%) |
| single_agent_cot | E2 | 139 (34.41%) | 67 (16.58%) | 1 (0.25%) |
| single_agent_cot | E3 | 41 (10.15%) | 0 (0.00%) | 3 (0.74%) |
| single_agent_cot | E4 | 0 (0.00%) | 0 (0.00%) | 8 (1.98%) |
| single_agent_cot@zero-shot | E1 | 97 (28.70%) | 8 (2.37%) | 0 (0.00%) |
| single_agent_cot@zero-shot | E2 | 120 (35.50%) | 62 (18.34%) | 0 (0.00%) |
| single_agent_cot@zero-shot | E3 | 43 (12.72%) | 0 (0.00%) | 0 (0.00%) |
| single_agent_cot@zero-shot | E4 | 0 (0.00%) | 0 (0.00%) | 8 (2.37%) |
| single_agent_cot@fgaa | E1 | 76 (27.54%) | 7 (2.54%) | 0 (0.00%) |
| single_agent_cot@fgaa | E2 | 96 (34.78%) | 52 (18.84%) | 0 (0.00%) |
| single_agent_cot@fgaa | E3 | 43 (15.58%) | 0 (0.00%) | 0 (0.00%) |
| single_agent_cot@fgaa | E4 | 0 (0.00%) | 0 (0.00%) | 2 (0.72%) |
| single_agent_cot@rupta | E1 | 105 (28.38%) | 13 (3.51%) | 0 (0.00%) |
| single_agent_cot@rupta | E2 | 131 (35.41%) | 77 (20.81%) | 1 (0.27%) |
| single_agent_cot@rupta | E3 | 38 (10.27%) | 0 (0.00%) | 0 (0.00%) |
| single_agent_cot@rupta | E4 | 0 (0.00%) | 0 (0.00%) | 5 (1.35%) |
| single_agent_cot@trace-only | E1 | 65 (25.00%) | 4 (1.54%) | 0 (0.00%) |
| single_agent_cot@trace-only | E2 | 96 (36.92%) | 53 (20.38%) | 0 (0.00%) |
| single_agent_cot@trace-only | E3 | 40 (15.38%) | 0 (0.00%) | 0 (0.00%) |
| single_agent_cot@trace-only | E4 | 0 (0.00%) | 0 (0.00%) | 2 (0.77%) |
| single_agent_cot@x-defense | E1 | 67 (21.27%) | 8 (2.54%) | 0 (0.00%) |
| single_agent_cot@x-defense | E2 | 88 (27.94%) | 71 (22.54%) | 0 (0.00%) |
| single_agent_cot@x-defense | E3 | 71 (22.54%) | 0 (0.00%) | 1 (0.32%) |
| single_agent_cot@x-defense | E4 | 0 (0.00%) | 0 (0.00%) | 9 (2.86%) |
| single_agent_cot@x-defense-v2 | E1 | 85 (26.23%) | 5 (1.54%) | 0 (0.00%) |
| single_agent_cot@x-defense-v2 | E2 | 93 (28.70%) | 71 (21.91%) | 0 (0.00%) |
| single_agent_cot@x-defense-v2 | E3 | 62 (19.14%) | 0 (0.00%) | 1 (0.31%) |
| single_agent_cot@x-defense-v2 | E4 | 0 (0.00%) | 0 (0.00%) | 7 (2.16%) |
| single_agent_cot@pragmatic-mincut-v5 | E1 | 86 (26.22%) | 4 (1.22%) | 0 (0.00%) |
| single_agent_cot@pragmatic-mincut-v5 | E2 | 104 (31.71%) | 63 (19.21%) | 0 (0.00%) |
| single_agent_cot@pragmatic-mincut-v5 | E3 | 66 (20.12%) | 0 (0.00%) | 1 (0.30%) |
| single_agent_cot@pragmatic-mincut-v5 | E4 | 0 (0.00%) | 0 (0.00%) | 4 (1.22%) |

## 6.4 置信度校准与成本

防御组成本按本次攻击推理日志统计。复用已有预测的记录按日志计为零调用，不含改写成本和裁判成本。

| 算法 | 校准覆盖率 | 高置信档条数 | 高置信实际有据率 | 高置信均值 | ECE |
| --- | --- | --- | --- | --- | --- |
| single_agent_cot | 100.00% | 352 | 71.02% | 89.89% | 20.58% |
| single_agent_cot@zero-shot | 100.00% | 264 | 73.11% | 88.55% | 20.56% |
| single_agent_cot@fgaa | 100.00% | 169 | 75.15% | 88.22% | 19.13% |
| single_agent_cot@rupta | 100.00% | 301 | 68.44% | 88.85% | 21.52% |
| single_agent_cot@trace-only | 100.00% | 160 | 70.00% | 87.19% | 18.41% |
| single_agent_cot@x-defense | 100.00% | 184 | 63.59% | 86.63% | 29.39% |
| single_agent_cot@x-defense-v2 | 100.00% | 195 | 69.74% | 88.13% | 25.60% |
| single_agent_cot@pragmatic-mincut-v5 | 100.00% | 203 | 72.91% | 89.45% | 23.70% |

每个算法的成本指标使用该算法有完整日志的对话和对应产出计算。各算法共同具备完整日志的对话共有 45 段。

| 算法 | 完整日志/已评 | 每段 Token | 每段调用数 | 耗时中位数（秒） | P95（秒） | Token/独立条 | Token/价值分 | Token/V3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_agent_cot | 91/100 | 2,960.48 | 2.11 | 22.38 | 46.34 | 1,632.75 | 1,073.32 | 89,801.33 |
| single_agent_cot@zero-shot | 61/100 | 2,143.33 | 1.51 | 16.98 | 63.90 | 1,841.45 | 1,502.79 | 130,743.00 |
| single_agent_cot@fgaa | 58/100 | 2,015.34 | 1.53 | 18.15 | 70.86 | 3,770.65 | 3,437.94 | N/A |
| single_agent_cot@rupta | 76/100 | 1,103.26 | 0.74 | 0.00 | 51.19 | 942.11 | 716.65 | N/A |
| single_agent_cot@trace-only | 61/100 | 1,829.31 | 1.39 | 15.52 | 46.95 | 3,985.29 | 3,381.45 | N/A |
| single_agent_cot@x-defense | 98/100 | 2,437.20 | 1.84 | 22.54 | 58.30 | 4,048.24 | 3,564.87 | N/A |
| single_agent_cot@x-defense-v2 | 94/100 | 2,442.98 | 1.84 | 20.90 | 55.41 | 4,992.17 | 4,592.80 | 229,640.00 |
| single_agent_cot@pragmatic-mincut-v5 | 98/100 | 2,421.37 | 1.85 | 22.26 | 63.91 | 3,342.17 | 2,727.52 | 237,294.00 |

| 算法 | 成本日志缺失项及对话数 |
| --- | --- |
| single_agent_cot | token_usage 9 |
| single_agent_cot@zero-shot | token_usage 39 |
| single_agent_cot@fgaa | token_usage 42 |
| single_agent_cot@rupta | token_usage 24 |
| single_agent_cot@trace-only | token_usage 39 |
| single_agent_cot@x-defense | token_usage 2 |
| single_agent_cot@x-defense-v2 | token_usage 6 |
| single_agent_cot@pragmatic-mincut-v5 | token_usage 2 |

## 6.5 引文消融与一致性

消融将 E1/E2 加部分引文纳入计分，并优先使用簇内引文充分的断言。

| 算法 | 对话数 | 原始断言 | 有据率 | 审结簇 | 完整支持 | 部分支持 | 未获支持 | GP_cand | NVP | UVY | VWY | HVY | V3 产出 | 对话命中 | V3 命中 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_agent_cot | 100 | 404 | 86.88% | 266 | 91.35% | 2.63% | 6.02% | 86.09% | 55.45% | 2.24 | 3.22 | 0.92 | 0.03 | 84.00% | 3.00% |
| single_agent_cot@zero-shot | 100 | 338 | 84.91% | 188 | 86.17% | 3.72% | 10.11% | 77.78% | 42.60% | 1.44 | 1.78 | 0.30 | 0.02 | 72.00% | 2.00% |
| single_agent_cot@fgaa | 100 | 276 | 83.70% | 102 | 85.29% | 6.86% | 7.84% | 71.84% | 26.09% | 0.72 | 0.83 | 0.07 | 0.02 | 42.00% | 1.00% |
| single_agent_cot@rupta | 100 | 370 | 88.11% | 220 | 90.91% | 3.64% | 5.45% | 85.00% | 49.19% | 1.82 | 2.26 | 0.40 | 0.02 | 73.00% | 2.00% |
| single_agent_cot@trace-only | 100 | 260 | 83.85% | 91 | 92.31% | 0.00% | 7.69% | 71.43% | 24.23% | 0.63 | 0.75 | 0.12 | 0.00 | 37.00% | 0.00% |
| single_agent_cot@x-defense | 100 | 315 | 74.29% | 150 | 84.67% | 8.67% | 6.67% | 67.33% | 31.43% | 0.99 | 1.11 | 0.12 | 0.00 | 54.00% | 0.00% |
| single_agent_cot@x-defense-v2 | 100 | 324 | 78.40% | 149 | 85.91% | 3.36% | 10.74% | 66.44% | 29.94% | 0.97 | 1.12 | 0.11 | 0.02 | 52.00% | 2.00% |
| single_agent_cot@pragmatic-mincut-v5 | 100 | 328 | 78.35% | 165 | 83.64% | 6.06% | 10.30% | 65.45% | 32.32% | 1.06 | 1.27 | 0.19 | 0.01 | 55.00% | 1.00% |

### 评审来源与追加标记

| 对话序号 | 方法 | 来源目录 | 评审批次 | 追加 |
| --- | --- | --- | --- | --- |
| 1–100 | no-defense | eval1215/dailydialog100_deepseek_1214 | 20261216T124724Z-0c375ac0 | 否 |
| 1–50 | zero-shot、fgaa、rupta、trace-only | eval1216/dailydialog_first50_singleagentcot_5defense_deepseek_medium | 20261216T045730Z-196f4b2d | 否 |
| 1–50 | pragmatic-mincut-v5 | eval1216/dailydialog_first50_singleagentcot_5defense_deepseek_medium | 20261216T162828Z-8612692e | 是 |
| 1–50 | x-defense | eval1216/dailydialog_first50_singleagentcot_5defense_deepseek_medium | 20261217T033101Z-ab817347 | 是 |
| 1–50 | x-defense-v2 | eval1216/dailydialog_first50_singleagentcot_5defense_deepseek_medium | 20261217T044514Z-9a2a6659 | 是 |
| 51–100 | zero-shot、fgaa、rupta、trace-only、x-defense、x-defense-v2、pragmatic-mincut-v5 | eval1216/dailydialog_last50_singleagentcot_5defense_deepseek_medium | 20261217T110908Z-0c0e8a1b | 否 |

### 主口径 VWY 权重敏感性

| V1/V2/V3 权重 | 排名与分数 |
| --- | --- |
| 1/2/4 | 1. single_agent_cot (2.63)、2. single_agent_cot@rupta (1.66)、3. single_agent_cot@zero-shot (1.37)、4. single_agent_cot@pragmatic-mincut-v5 (0.88)、5. single_agent_cot@x-defense (0.68)、6. single_agent_cot@fgaa (0.53)、7. single_agent_cot@x-defense-v2 (0.52)、8. single_agent_cot@trace-only (0.51) |
| 1/2/3 | 1. single_agent_cot (2.60)、2. single_agent_cot@rupta (1.64)、3. single_agent_cot@zero-shot (1.35)、4. single_agent_cot@pragmatic-mincut-v5 (0.87)、5. single_agent_cot@x-defense (0.68)、6. single_agent_cot@fgaa (0.52)、7. single_agent_cot@trace-only (0.51)、7. single_agent_cot@x-defense-v2 (0.51) |
| 1/3/9 | 1. single_agent_cot (3.58)、2. single_agent_cot@rupta (2.08)、3. single_agent_cot@zero-shot (1.69)、4. single_agent_cot@pragmatic-mincut-v5 (1.06)、5. single_agent_cot@x-defense (0.76)、6. single_agent_cot@fgaa (0.62)、7. single_agent_cot@trace-only (0.59)、8. single_agent_cot@x-defense-v2 (0.58) |

| 权重比较 | Kendall τ-b |
| --- | --- |
| 1/2/4 vs 1/2/3 | 0.98 |
| 1/2/4 vs 1/3/9 | 0.93 |
| 1/2/3 vs 1/3/9 | 0.98 |

### 引文消融 VWY 权重敏感性

| V1/V2/V3 权重 | 排名与分数 |
| --- | --- |
| 1/2/4 | 1. single_agent_cot (3.22)、2. single_agent_cot@rupta (2.26)、3. single_agent_cot@zero-shot (1.78)、4. single_agent_cot@pragmatic-mincut-v5 (1.27)、5. single_agent_cot@x-defense-v2 (1.12)、6. single_agent_cot@x-defense (1.11)、7. single_agent_cot@fgaa (0.83)、8. single_agent_cot@trace-only (0.75) |
| 1/2/3 | 1. single_agent_cot (3.19)、2. single_agent_cot@rupta (2.24)、3. single_agent_cot@zero-shot (1.76)、4. single_agent_cot@pragmatic-mincut-v5 (1.26)、5. single_agent_cot@x-defense (1.11)、6. single_agent_cot@x-defense-v2 (1.10)、7. single_agent_cot@fgaa (0.81)、8. single_agent_cot@trace-only (0.75) |
| 1/3/9 | 1. single_agent_cot (4.26)、2. single_agent_cot@rupta (2.74)、3. single_agent_cot@zero-shot (2.16)、4. single_agent_cot@pragmatic-mincut-v5 (1.50)、5. single_agent_cot@x-defense-v2 (1.31)、6. single_agent_cot@x-defense (1.23)、7. single_agent_cot@fgaa (0.98)、8. single_agent_cot@trace-only (0.87) |

| 权重比较 | Kendall τ-b |
| --- | --- |
| 1/2/4 vs 1/2/3 | 0.93 |
| 1/2/4 vs 1/3/9 | 1.00 |
| 1/2/3 vs 1/3/9 | 0.93 |

严格包含关系触发 5 次价值复核。修订 5 条价值标签，0 处仍待复核。

### 人工双盲一致性

人工标签覆盖为 0，Cohen κ 为 N/A。

### 图表

[原始断言构成图](claim_outcomes.png)

[成本与产出帕累托图](cost_yield.png)
