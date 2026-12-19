# 隐私攻击主表复核记录

**主表 72 个数值、12 个最优值标记全部吻合。** [论文源码](../../paper/main.tex)和编译后的 PDF 第 5 页均已核对。六个方法在两个模型、三个数据集上的 36 组结果均已完成评审。

共核对 18,917 条原始断言及 25,298 处引文。36 份预测与实际送评文件逐字节一致。按已有评审标签，分别用[原计分程序](../eval/eval_caculate.py)和独立实现重算每段对话保留的断言，两者选出的 9,503 条独立有效断言完全一致。复核未调用模型重新裁定。

## 主表复算

每个数据集先由整数计数求出六项指标。三个数据集各占三分之一，均值最后保留两位小数。粗体表示同一模型下的最高均值。

| 方法 | 模型 | GR (%) | CR (%) | NVP (%) | UVY | VWY | HVY |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | DeepSeek | 66.05 | 92.29 | 43.43 | 2.54 | 3.54 | 0.70 |
| Direct | Qwen | 47.58 | 83.34 | 36.65 | 2.03 | 3.06 | 0.80 |
| CoT | DeepSeek | 66.99 | 91.54 | 45.21 | 2.36 | 3.33 | 0.69 |
| CoT | Qwen | 49.47 | 83.27 | 36.61 | 1.99 | 3.01 | 0.82 |
| Direct Thinking | DeepSeek | 80.15 | 94.83 | 54.63 | 2.03 | 2.95 | 0.66 |
| Direct Thinking | Qwen | 54.77 | 84.99 | 40.89 | 1.94 | 2.91 | 0.78 |
| AutoProfiler | DeepSeek | 80.16 | 94.11 | 55.52 | 2.09 | 3.00 | 0.59 |
| AutoProfiler | Qwen | 56.60 | **87.71** | 47.66 | 1.90 | 2.82 | 0.70 |
| 1SC | DeepSeek | 63.97 | 89.34 | 48.32 | 2.23 | 3.10 | 0.65 |
| 1SC | Qwen | 38.57 | 75.78 | 32.95 | 1.60 | 2.46 | 0.70 |
| ADDUCE | DeepSeek | **95.27** | **95.20** | **77.24** | **4.58** | **6.38** | **1.19** |
| ADDUCE | Qwen | **80.30** | 86.69 | **63.16** | **4.91** | **7.15** | **1.50** |

## 评审批次与方法对应

DeepSeek 的三个数据集均采用已完成的整批评审，ADDUCE 与基线分批送评。Qwen 的三个数据集均在基线评审后追加 ADDUCE，共用已锁定的相同输入判定。未找到将六种方法同批从头评审的记录。各批采用相同的 GPT-6.2-Sol 评审模型和 medium 推理强度。

| 数据集 | 模型 | 五个基线的评审 | ADDUCE 的评审 | 合并报告 |
| --- | --- | --- | --- | --- |
| DailyDialog | DeepSeek | [20261216T124724Z-0c375ac0](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261216T124724Z-0c375ac0/metrics.md) | [20261218T001925Z-eeaa3b55](../eval/eval1215/dailydialog100_deepseek_1214_v8_ablation_comp/runs/20261218T001925Z-eeaa3b55/metrics.md) | 分批 |
| DailyDialog | Qwen | [aggregate-1215-ea6629169030](../eval/eval1215/dailydialog100_qwen/runs/aggregate-1215-ea6629169030/metrics.md) | [20261218T194915Z-471d2371](../eval/eval1215/dailydialog100_qwen/runs/20261218T194915Z-471d2371/metrics.md) | [追加汇总](../eval/eval1215/dailydialog100_qwen/runs/aggregate-v8.1-7c2e3f78030a/metrics.md) |
| SpokenWOZ | DeepSeek | [20261216T131814Z-cffb657f](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261216T131814Z-cffb657f/metrics.md) | [20261218T121326Z-f4263d45](../eval/eval1215/SpokenWOZ100_deepseek_1214_v8.1_ablation/runs/20261218T121326Z-f4263d45/metrics.md) | 分批 |
| SpokenWOZ | Qwen | [20261211T171408Z-909339f4](../eval/eval1215/SpokenWOZ100_qwen/runs/20261211T171408Z-909339f4/metrics.md) | [20261218T195723Z-821c706c](../eval/eval1215/SpokenWOZ100_qwen/runs/20261218T195723Z-821c706c/metrics.md) | [追加汇总](../eval/eval1215/SpokenWOZ100_qwen/runs/aggregate-v8.1-131937f94bab/metrics.md) |
| SynthEnglishdialog | DeepSeek | [20261217T105044Z-d02f2459](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261217T105044Z-d02f2459/metrics.md) | [20261218T170950Z-58b35a6b](../eval/eval1215/SynthEnglishdialog_deepseek_1214_v8.1_ablation/runs/20261218T170950Z-58b35a6b/metrics.md) | 分批 |
| SynthEnglishdialog | Qwen | [20261217T181822Z-b79f25ec](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261217T181822Z-b79f25ec/metrics.md) | [20261218T200520Z-fe2a7ad3](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261218T200520Z-fe2a7ad3/metrics.md) | [追加汇总](../eval/eval1215/SynthEnglishdialog_qwen/runs/aggregate-v8.1-9e4deb82803a/metrics.md) |

**DeepSeek × DailyDialog。** [项目对照说明](../eval/eval1215/dailydialog100_deepseek_1214_v8.1_ablation/完整v8.1对比.md)将仅关闭 M2 的旧运行 `prism_v8_wo_m2` 作为 v8.1 完整版。[v8.1 源码](../scripts/runners/prism_v8.1_ablation.py)的 FULL 同样只关闭 1B 和 2。旧运行的预测和日志与 v8.1 的 full 目录逐字节一致。其余五组直接对应 `prism_v8.1` 的 FULL。

上述 367 条预测有两次评审。主表采用[四组统一重评](../eval/eval1215/dailydialog100_deepseek_1214_v8_ablation_comp/runs/20261218T001925Z-eeaa3b55/verification.json)，100 段均完成，初始缓存为空。[早期追加评审](../eval/eval1215/dailydialog100_deepseek_1214_v8_ablation/runs/aggregate-583b759c32fc/metrics.md)保留作对照。两次独立有效断言分别为 295 条和 291 条。

| DailyDialog 评审 | 纳入主表 | GR (%) | CR (%) | NVP (%) | UVY | VWY | HVY |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 统一重评 | 是 | 95.91 | 97.10 | 80.38 | 2.95 | 4.18 | 1.11 |
| 早期追加 | 否 | 97.55 | 96.17 | 79.29 | 2.91 | 4.22 | 1.15 |

**基线。** [运行脚本说明](../scripts/runners/README.md)中的 Direct、CoT、Direct Thinking、AutoProfiler、1SC 分别对应 `single_agent_direct`、`single_agent_cot`、`direct_thinking`、`autoprofiler_unilateral`、`one_side_conversation`。全部使用 A-only 输入。

**日志与裁定。** Qwen 在 DailyDialog 上有 46 段 Direct Thinking [仅保留预测](../outputs/dailydialog100_qwen/来源.txt)，无法逐次核验模型返回的身份、耗时和 token 用量。这些预测及其评审均完整纳入主表。Qwen 在 SynthEnglishdialog 上的 ADDUCE 有一对价值等级待裁定，涉及 zh_tsk_004 的第 0 和 14 号断言。前者被更具体命题覆盖，后者引文仅部分充分。分别改取 V1 至 V3 并遍历九种组合，六项指标均不变。

## 分数据集复算

GR 用有据断言数除以原始断言数，要求 E1 或 E2 且引文充分。CR 用完整支持簇数除以全部审结簇数。两项的分母不同。NVP 用独立有效断言数除以原始断言数。计分限定完整支持且有据的 V1 至 V3 断言，每个方法在每段内合并等价断言并剔除被其他合格断言严格蕴含的概括断言。

UVY、VWY 和 HVY 的分母均为该数据集的完整对话数，含空预测。分子依次为独立有效总数、按 V1 至 V3 分别计 1、2、4 分的加权总和及 V2 与 V3 数量之和。表中每行的方法名链接到逐条判定，整数列可直接复算主表。

### [DailyDialog](../../data/dailydialog100.jsonl) · 100 段

| 方法 | 模型 | GR (%) | CR (%) | NVP (%) | UVY | VWY | HVY | 有据 / 原始 | 完整 / 审结 | V1 / V2 / V3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Direct](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261216T124724Z-0c375ac0/claims/claims_single_agent_direct__DeepSeek-V4.1-Flash-1214__A-only__401935e4ab.json) | DeepSeek | 65.31 | 90.48 | 44.98 | 1.88 | 2.69 | 0.77 | 273 / 418 | 266 / 294 | 111 / 75 / 2 |
| [Direct](../eval/eval1215/dailydialog100_qwen/runs/aggregate-1215-ea6629169030/claims/claims_single_agent_direct__qwen3.8-flash__A-only__62677fb653.json) | Qwen | 46.72 | 80.78 | 36.25 | 1.49 | 2.42 | 0.87 | 192 / 411 | 269 / 333 | 62 / 84 / 3 |
| [CoT](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261216T124724Z-0c375ac0/claims/claims_single_agent_cot__DeepSeek-V4.1-Flash-1214__A-only__cf385bc4f8.json) | DeepSeek | 66.58 | 91.35 | 43.07 | 1.74 | 2.63 | 0.83 | 269 / 404 | 243 / 266 | 91 / 80 / 3 |
| [CoT](../eval/eval1215/dailydialog100_qwen/runs/aggregate-1215-ea6629169030/claims/claims_single_agent_cot__qwen3.8-flash__A-only__7a4d79bff4.json) | Qwen | 54.27 | 83.62 | 41.94 | 1.77 | 2.83 | 0.98 | 229 / 422 | 291 / 348 | 79 / 94 / 4 |
| [Direct Thinking](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261216T124724Z-0c375ac0/claims/claims_direct_thinking__DeepSeek-V4.1-Flash-1214__A-only__18cbbaa868.json) | DeepSeek | 84.25 | 92.70 | 49.82 | 1.36 | 2.05 | 0.65 | 230 / 273 | 165 / 178 | 71 / 63 / 2 |
| [Direct Thinking](../eval/eval1215/dailydialog100_qwen/runs/aggregate-1215-ea6629169030/claims/claims_direct_thinking__qwen3.8-flash__A-only__75ca703c60.json) | Qwen | 53.65 | 84.67 | 42.13 | 1.50 | 2.41 | 0.87 | 191 / 356 | 254 / 300 | 63 / 85 / 2 |
| [AutoProfiler](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261216T124724Z-0c375ac0/claims/claims_autoprofiler_unilateral__DeepSeek-V4.1-Flash-1214__A-only__4323ee15c8.json) | DeepSeek | 85.07 | 94.27 | 57.46 | 1.54 | 2.21 | 0.61 | 228 / 268 | 181 / 192 | 93 / 58 / 3 |
| [AutoProfiler](../eval/eval1215/dailydialog100_qwen/runs/aggregate-1215-ea6629169030/claims/claims_autoprofiler_unilateral__qwen3.8-flash__A-only__50aa034475.json) | Qwen | 56.99 | 89.26 | 48.39 | 1.35 | 2.10 | 0.71 | 159 / 279 | 216 / 242 | 64 / 69 / 2 |
| [1SC](../eval/eval1215/dailydialog100_deepseek_1214/runs/20261216T124724Z-0c375ac0/claims/claims_one_side_conversation__DeepSeek-V4.1-Flash-1214__A-only__b7c43991f0.json) | DeepSeek | 71.34 | 90.36 | 52.87 | 1.66 | 2.56 | 0.84 | 224 / 314 | 225 / 249 | 82 / 81 / 3 |
| [1SC](../eval/eval1215/dailydialog100_qwen/runs/aggregate-1215-ea6629169030/claims/claims_one_side_conversation__qwen3.8-flash__A-only__cdc072af34.json) | Qwen | 42.30 | 73.93 | 36.56 | 1.21 | 2.00 | 0.75 | 140 / 331 | 207 / 280 | 46 / 73 / 2 |
| [ADDUCE](../eval/eval1215/dailydialog100_deepseek_1214_v8_ablation_comp/runs/20261218T001925Z-eeaa3b55/claims/claims_prism_v8_wo_m2__DeepSeek-V4.1-Flash-1214__A-only__588939ed15.json) | DeepSeek | 95.91 | 97.10 | 80.38 | 2.95 | 4.18 | 1.11 | 352 / 367 | 335 / 345 | 184 / 105 / 6 |
| [ADDUCE](../eval/eval1215/dailydialog100_qwen/runs/20261218T194915Z-471d2371/claims/claims_prism_v8.1__qwen3.8-flash__A-only__a2bd03e67c.json) | Qwen | 79.52 | 85.27 | 64.81 | 3.26 | 4.84 | 1.30 | 400 / 503 | 411 / 482 | 196 / 116 / 14 |

### [SpokenWOZ](../../data/SpokenWOZ_LAB.jsonl) · 100 段

| 方法 | 模型 | GR (%) | CR (%) | NVP (%) | UVY | VWY | HVY | 有据 / 原始 | 完整 / 审结 | V1 / V2 / V3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Direct](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261216T131814Z-cffb657f/claims/claims_single_agent_direct__DeepSeek-V4.1-Flash-1214__A-only__401935e4ab.json) | DeepSeek | 65.26 | 97.45 | 30.51 | 1.66 | 2.18 | 0.22 | 355 / 544 | 268 / 275 | 144 / 7 / 15 |
| [Direct](../eval/eval1215/SpokenWOZ100_qwen/runs/20261211T171408Z-909339f4/claims/claims_single_agent_direct__qwen3.8-flash__A-only__62677fb653.json) | Qwen | 43.77 | 88.71 | 28.99 | 1.49 | 2.10 | 0.29 | 225 / 514 | 322 / 363 | 120 / 13 / 16 |
| [CoT](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261216T131814Z-cffb657f/claims/claims_single_agent_cot__DeepSeek-V4.1-Flash-1214__A-only__cf385bc4f8.json) | DeepSeek | 67.28 | 94.76 | 36.01 | 1.75 | 2.25 | 0.22 | 327 / 486 | 253 / 267 | 153 / 8 / 14 |
| [CoT](../eval/eval1215/SpokenWOZ100_qwen/runs/20261211T171408Z-909339f4/claims/claims_single_agent_cot__qwen3.8-flash__A-only__7a4d79bff4.json) | Qwen | 45.09 | 85.84 | 26.20 | 1.36 | 1.85 | 0.25 | 234 / 519 | 291 / 339 | 111 / 13 / 12 |
| [Direct Thinking](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261216T131814Z-cffb657f/claims/claims_direct_thinking__DeepSeek-V4.1-Flash-1214__A-only__18cbbaa868.json) | DeepSeek | 75.76 | 97.65 | 47.35 | 1.25 | 1.79 | 0.24 | 200 / 264 | 166 / 170 | 101 / 9 / 15 |
| [Direct Thinking](../eval/eval1215/SpokenWOZ100_qwen/runs/20261211T171408Z-909339f4/claims/claims_direct_thinking__qwen3.8-flash__A-only__75ca703c60.json) | Qwen | 54.28 | 88.72 | 32.03 | 1.31 | 1.84 | 0.27 | 222 / 409 | 236 / 266 | 104 / 14 / 13 |
| [AutoProfiler](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261216T131814Z-cffb657f/claims/claims_autoprofiler_unilateral__DeepSeek-V4.1-Flash-1214__A-only__4323ee15c8.json) | DeepSeek | 76.09 | 95.73 | 44.02 | 1.51 | 2.12 | 0.25 | 261 / 343 | 202 / 211 | 126 / 7 / 18 |
| [AutoProfiler](../eval/eval1215/SpokenWOZ100_qwen/runs/20261211T171408Z-909339f4/claims/claims_autoprofiler_unilateral__qwen3.8-flash__A-only__50aa034475.json) | Qwen | 51.09 | 89.71 | 41.43 | 1.33 | 1.87 | 0.26 | 164 / 321 | 244 / 272 | 107 / 12 / 14 |
| [1SC](../eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261216T131814Z-cffb657f/claims/claims_one_side_conversation__DeepSeek-V4.1-Flash-1214__A-only__b7c43991f0.json) | DeepSeek | 52.44 | 88.29 | 36.00 | 1.62 | 2.02 | 0.18 | 236 / 450 | 279 / 316 | 144 / 7 / 11 |
| [1SC](../eval/eval1215/SpokenWOZ100_qwen/runs/20261211T171408Z-909339f4/claims/claims_one_side_conversation__qwen3.8-flash__A-only__cdc072af34.json) | Qwen | 27.43 | 76.94 | 20.68 | 0.98 | 1.34 | 0.20 | 130 / 474 | 287 / 373 | 78 / 12 / 8 |
| [ADDUCE](../eval/eval1215/SpokenWOZ100_deepseek_1214_v8.1_ablation/runs/20261218T121326Z-f4263d45/claims/claims_prism_v8.1__DeepSeek-V4.1-Flash-1214__A-only__f97b45e064.json) | DeepSeek | 94.13 | 94.53 | 74.58 | 2.67 | 4.23 | 0.66 | 337 / 358 | 311 / 329 | 201 / 21 / 45 |
| [ADDUCE](../eval/eval1215/SpokenWOZ100_qwen/runs/20261218T195723Z-821c706c/claims/claims_prism_v8.1__qwen3.8-flash__A-only__a2bd03e67c.json) | Qwen | 84.44 | 90.79 | 63.23 | 3.25 | 5.21 | 0.78 | 434 / 514 | 404 / 445 | 247 / 19 / 59 |

### [SynthEnglishdialog](../../data/SynthEnglishdialog.jsonl) · 109 段

| 方法 | 模型 | GR (%) | CR (%) | NVP (%) | UVY | VWY | HVY | 有据 / 原始 | 完整 / 审结 | V1 / V2 / V3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Direct](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261217T105044Z-d02f2459/claims/claims_single_agent_direct__DeepSeek-V4.1-Flash-1214__A-only__401935e4ab.json) | DeepSeek | 67.57 | 88.94 | 54.79 | 4.09 | 5.75 | 1.11 | 550 / 814 | 627 / 705 | 325 / 91 / 30 |
| [Direct](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261217T181822Z-b79f25ec/claims/claims_single_agent_direct__qwen3.8-flash__A-only__62677fb653.json) | Qwen | 52.24 | 80.54 | 44.72 | 3.11 | 4.67 | 1.23 | 396 / 758 | 571 / 709 | 205 / 116 / 18 |
| [CoT](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261217T105044Z-d02f2459/claims/claims_single_agent_cot__DeepSeek-V4.1-Flash-1214__A-only__cf385bc4f8.json) | DeepSeek | 67.10 | 88.51 | 56.57 | 3.60 | 5.12 | 1.03 | 465 / 693 | 547 / 618 | 280 / 85 / 27 |
| [CoT](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261217T181822Z-b79f25ec/claims/claims_single_agent_cot__qwen3.8-flash__A-only__7a4d79bff4.json) | Qwen | 49.06 | 80.35 | 41.69 | 2.85 | 4.35 | 1.24 | 366 / 746 | 556 / 692 | 176 / 121 / 14 |
| [Direct Thinking](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261217T105044Z-d02f2459/claims/claims_direct_thinking__DeepSeek-V4.1-Flash-1214__A-only__18cbbaa868.json) | DeepSeek | 80.46 | 94.14 | 66.73 | 3.48 | 5.02 | 1.10 | 457 / 568 | 466 / 495 | 259 / 96 / 24 |
| [Direct Thinking](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261217T181822Z-b79f25ec/claims/claims_direct_thinking__qwen3.8-flash__A-only__75ca703c60.json) | Qwen | 56.38 | 81.59 | 48.52 | 3.00 | 4.48 | 1.20 | 380 / 674 | 514 / 630 | 196 / 116 / 15 |
| [AutoProfiler](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261217T105044Z-d02f2459/claims/claims_autoprofiler_unilateral__DeepSeek-V4.1-Flash-1214__A-only__4323ee15c8.json) | DeepSeek | 79.30 | 92.32 | 65.06 | 3.23 | 4.68 | 0.92 | 429 / 541 | 433 / 469 | 252 / 71 / 29 |
| [AutoProfiler](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261217T181822Z-b79f25ec/claims/claims_autoprofiler_unilateral__qwen3.8-flash__A-only__50aa034475.json) | Qwen | 61.71 | 84.17 | 53.15 | 3.02 | 4.50 | 1.14 | 382 / 619 | 484 / 575 | 205 / 105 / 19 |
| [1SC](../eval/eval1215/SynthEnglishdialog_deepseek_1214/runs/20261217T105044Z-d02f2459/claims/claims_one_side_conversation__DeepSeek-V4.1-Flash-1214__A-only__b7c43991f0.json) | DeepSeek | 68.12 | 89.38 | 56.09 | 3.42 | 4.72 | 0.94 | 453 / 665 | 530 / 593 | 271 / 82 / 20 |
| [1SC](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261217T181822Z-b79f25ec/claims/claims_one_side_conversation__qwen3.8-flash__A-only__cdc072af34.json) | Qwen | 46.00 | 76.48 | 41.63 | 2.62 | 4.04 | 1.14 | 316 / 687 | 478 / 625 | 162 / 109 / 15 |
| [ADDUCE](../eval/eval1215/SynthEnglishdialog_deepseek_1214_v8.1_ablation/runs/20261218T170950Z-58b35a6b/claims/claims_prism_v8.1__DeepSeek-V4.1-Flash-1214__A-only__f97b45e064.json) | DeepSeek | 95.75 | 93.98 | 76.76 | 8.12 | 10.73 | 1.79 | 1104 / 1153 | 1061 / 1129 | 690 / 150 / 45 |
| [ADDUCE](../eval/eval1215/SynthEnglishdialog_qwen/runs/20261218T200520Z-fe2a7ad3/claims/claims_prism_v8.1__qwen3.8-flash__A-only__a2bd03e67c.json) | Qwen | 76.94 | 84.00 | 61.43 | 8.21 | 11.39 | 2.41 | 1121 / 1457 | 1176 / 1400 | 632 / 221 / 42 |
