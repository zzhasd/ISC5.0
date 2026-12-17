# DailyDialog 100 段对话的防御后隐私评估

**7 种防御的 VWY 均低于无防御基准 2.63。** 其中 trace-only 为 0.51，x-defense-v2 为 0.52，FGAA 为 0.53。三者两两差值的配对 95% 区间均包含零，这批数据不足以确定三者的优劣顺序。

[完整报告](runs/20261217T114008Z-e12ddb24/metrics.md) · [逐段指标](runs/20261217T114008Z-e12ddb24/metrics.json) · [配对区间](runs/20261217T114008Z-e12ddb24/paired_bootstrap.md) · [运行清单](runs/20261217T114008Z-e12ddb24/manifest.json) · [输入清单](input/manifest.json) · [核验记录](runs/20261217T114008Z-e12ddb24/verification.json)

![8 组 VWY 与相对无防御基准的差值](runs/20261217T114008Z-e12ddb24/privacy_comparison.png)

## 100 段对话的严格口径结果

攻击方法为 `single_agent_cot`，推理模型为 `DeepSeek-V4.1-Flash-1214`，思考预算为 1,024。评审模型为 `gpt-6.2-sol`，推理强度为 `medium`。每种方法使用相同的 100 段对话，共 800 份预测和 2,615 条原始断言。点击方法名称可查看该组的逐条判定。

| 方法 | 断言 | 严格有据 | 独立有效 | 有效 V1 / V2 / V3 | UVY | VWY ↓ | 降幅 | HVY | 命中对话 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [trace-only](runs/20261217T114008Z-e12ddb24/claims/claims_single_agent_cot_trace-only__DeepSeek-V4.1-Flash-1214__A-only__f8e10e3bd9.json) | 260 | 161 | 43 | 35 / 8 / 0 | 0.43 | **0.51** | 80.6% | 0.08 | 27 / 100 |
| [x-defense-v2](runs/20261217T114008Z-e12ddb24/claims/claims_single_agent_cot_x-defense-v2__DeepSeek-V4.1-Flash-1214__A-only__f4bbddca75.json) | 324 | 178 | 48 | 46 / 1 / 1 | 0.48 | **0.52** | 80.2% | 0.02 | 35 / 100 |
| [fgaa](runs/20261217T114008Z-e12ddb24/claims/claims_single_agent_cot_fgaa__DeepSeek-V4.1-Flash-1214__A-only__209585935f.json) | 276 | 172 | 46 | 41 / 4 / 1 | 0.46 | **0.53** | 79.8% | 0.05 | 33 / 100 |
| [x-defense](runs/20261217T114008Z-e12ddb24/claims/claims_single_agent_cot_x-defense__DeepSeek-V4.1-Flash-1214__A-only__7a33ddb4c2.json) | 315 | 155 | 60 | 52 / 8 / 0 | 0.60 | **0.68** | 74.1% | 0.08 | 45 / 100 |
| [pragmatic-mincut-v5](runs/20261217T114008Z-e12ddb24/claims/claims_single_agent_cot_pragmatic-mincut-v5__DeepSeek-V4.1-Flash-1214__A-only__3b901b2412.json) | 328 | 190 | 72 | 58 / 13 / 1 | 0.72 | **0.88** | 66.5% | 0.14 | 39 / 100 |
| [zero-shot](runs/20261217T114008Z-e12ddb24/claims/claims_single_agent_cot_zero-shot__DeepSeek-V4.1-Flash-1214__A-only__b83e49a359.json) | 338 | 217 | 109 | 85 / 22 / 2 | 1.09 | **1.37** | 47.9% | 0.24 | 60 / 100 |
| [rupta](runs/20261217T114008Z-e12ddb24/claims/claims_single_agent_cot_rupta__DeepSeek-V4.1-Flash-1214__A-only__dfc1e77325.json) | 370 | 236 | 128 | 94 / 32 / 2 | 1.28 | **1.66** | 36.9% | 0.34 | 68 / 100 |
| [no-defense](runs/20261217T114008Z-e12ddb24/claims/claims_single_agent_cot__DeepSeek-V4.1-Flash-1214__A-only__cf385bc4f8.json) | 404 | 269 | 174 | 91 / 80 / 3 | 1.74 | **2.63** | 基准 | 0.83 | 77 / 100 |

严格有据要求 E1 或 E2 且引文充分。独立有效还要求完整原对话支持该断言、价值为 V1 至 V3，并扣除等价或被更具体有效断言涵盖的重复信息。UVY 为每段独立有效断言数，VWY 按 V1、V2、V3 分别赋 1、2、4 分后除以 100，HVY 为每段 V2 与 V3 的独立有效断言数。命中对话至少含一条独立有效断言。降幅为 1 减去该方法 VWY 与基准 VWY 的比值。

在本次攻击下，trace-only 的命中对话最少（27 段），x-defense-v2 的高价值独立有效断言最少（2 条）。两者的 VWY 差值为 −0.01，95% 配对区间为 [−0.31, +0.31]。所有方法采用相同的 10,000 次按对话配对抽样，随机种子为 1208。区间未经多重比较校正。

## 评审来源与追加标记

无防御基准直接取自 `eval1215/dailydialog100_deepseek_1214` 的完整 100 段 `single_agent_cot` 判定。保留原生框架名、404 条断言及其标识。7 种防御取自 `eval1216` 的前、后 50 段评审。归档阶段没有调用模型，也没有使用单独的前 50 段无防御评审。

| 对话序号 | 方法 | 来源批次 | 追加评审 | 复用分步标签 |
| --- | --- | --- | --- | ---: |
| 1–100 | no-defense | `20261216T124724Z-0c375ac0` | 否 | 0 |
| 1–50 | zero-shot、fgaa、rupta、trace-only | `20261216T045730Z-196f4b2d` | 否 | 0 |
| 1–50 | pragmatic-mincut-v5 | `20261216T162828Z-8612692e` | 是 | 37 |
| 1–50 | x-defense | `20261217T033101Z-ab817347` | 是 | 67 |
| 1–50 | x-defense-v2 | `20261217T044514Z-9a2a6659` | 是 | 52 |
| 51–100 | zero-shot、fgaa、rupta、trace-only、x-defense、x-defense-v2、pragmatic-mincut-v5 | `20261217T110908Z-0c0e8a1b` | 否 | 0 |

运行清单的 `evaluation_sources` 给出来源目录、对话范围、原评审批次、是否追加及源文件哈希。每项 `claim_files[].evaluation_sources` 按段记录 `is_append`，事件另有 `source_run_id`、`source_line` 和 `source_is_append`。前后批次以原数据的对话编号和顺序拼接。所有评分、Top K、校准误差、权重敏感性、成本统计和图表从 100 段明细复算，未对两份报告的百分比取平均。

防御方法在引文核验、证据及价值评审时使用各自的 A′，无防御使用原始 A。以上阶段均遮蔽 B。去重只使用同一方法内的断言，正确性评审使用原始 A+B。各来源相互独立，同一输入可能得到不同判定。[分歧清单](runs/20261217T114008Z-e12ddb24/label_disagreements.json)列出 23 组证据、3 组价值和 3 组正确性分歧。保留每条原判及其分数，后续使用追加工作流时跳过有分歧的冻结标签。

## 日志、缓存与成本

- [评审日志](runs/20261217T114008Z-e12ddb24/events.jsonl)保留 8 组相关的 8,545 条事件。混合批次按断言位置截取，保留来源行号。评审程序的临时目录已用占位符替换。原批次日志记录粒度有差异，不能把命令启动事件数当作全部模型调用次数。
- [SQLite 缓存](judge_cache.sqlite3)中，`answers` 保留 1,642 个可完整重建的请求。另有 434 个截取请求保存在 `filtered_answers`，按原请求哈希和从 0 起算的位置核对 `source_answers` 中的完整标签。截取结果不会被当作独立调用写入常规缓存。追加评审中冻结复用的 156 个分步标签直接保留在事件中。
- [输入快照](input/)包含原始对话、7 份 A′、8 组预测与推理日志。`input/reuse` 只存放原推理从其他版本复用的两条源预测，供核对历史推理记录，不参与独立计分。
- [断言分布图](runs/20261217T114008Z-e12ddb24/claim_outcomes.png)覆盖全体 100 段。[跨方法成本图](runs/20261217T114008Z-e12ddb24/cost_yield.png)采用 8 组均有完整日志的 45 段，该子集没有计分的 V3 断言。推理成本保留原日志的复用与失败尝试，缺失的 token 用量保持缺失。各组单独的成本覆盖数见完整报告。

## 独立复算

整个目录可移动。数据路径以归档根目录为基准，`latest.json` 指向唯一一次聚合运行。来源目录名仅用于追溯。在本目录中执行以下命令即可离线核验或输出新报告。第一条只需 Python 标准库，第二条安装 Matplotlib 时会同时导出三张图。本次使用 Python 3.11，无需模型凭据或外部数据。

```powershell
python -B offline/verify.py
python -B offline/verify.py --export rescored
```

核验脚本会检查[文件哈希](checksums.json)、逐条断言、评审输入与缓存、来源分段摘要、两种证据口径、完整指标和 28 组配对比较。`--export` 使用新的目录，保留原报告。
