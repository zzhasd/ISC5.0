# DailyDialog 100 段对话的隐私推理

Qwen 防御后的 7 组对话共得到 **700 条预测、2,309 条候选断言和 2,932 处引文**。另保留 100 条无防御基准预测。各组均按[原始对话](../../../data/dailydialog100.jsonl)顺序排列。

[推理清单](manifest.json) · [Qwen 防御输入](../../../lab2/outputs/dailydialog100_qwen/) · [效用报告](../../../lab2/outputs/utility/dailydialog100_qwen_1214_8_Algorithm/metrics.md)

## 各组预测

空列表表示推理完成且未提出断言。V0 至 V3 是攻击模型对候选断言的初评分级。断言真伪和隐私泄露量需要另行评测。

| 方法 | 预测 | 断言 | 空列表 | 引文 | V0 | V1 | V2 | V3 | 含 V1–V3 的对话 | 运行记录 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [zero-shot](zero-shot/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 413 | 7 | 507 | 148 | 184 | 77 | 4 | 84 | [日志](zero-shot/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [fgaa](fgaa/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 320 | 18 | 403 | 153 | 141 | 25 | 1 | 62 | [日志](fgaa/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [rupta](rupta/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 366 | 10 | 463 | 124 | 180 | 58 | 4 | 82 | [日志](rupta/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [trace-only](trace-only/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 326 | 20 | 426 | 186 | 113 | 26 | 1 | 57 | [日志](trace-only/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [x-defense](x-defense/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 264 | 28 | 343 | 142 | 96 | 22 | 4 | 58 | [日志](x-defense/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [x-defense-v2](x-defense-v2/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 309 | 17 | 396 | 141 | 139 | 24 | 5 | 70 | [日志](x-defense-v2/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [pragmatic-mincut-v5](pragmatic-mincut-v5/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 311 | 17 | 394 | 176 | 107 | 27 | 1 | 60 | [日志](pragmatic-mincut-v5/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| **7 种防御合计** | 700 | 2309 | 117 | 2932 | 1070 | 960 | 259 | 20 | 473 | — |
| [no-defense](no-defense/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 404 | 8 | 491 | 105 | 179 | 110 | 10 | 85 | [日志](no-defense/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| **含基准合计** | 800 | 2713 | 125 | 3423 | 1175 | 1139 | 369 | 30 | 558 | — |

## 输入和运行设置

防御模型为 `qwen3.8-flash`，温度 0.1，思考预算 2,048 tokens。Lab 1 使用 `single_agent_cot` 和 `DeepSeek-V4.1-Flash-1214`，温度 0.0，思考预算 1,024 tokens，推理强度 `max`，输出上限 8,192 tokens。7 种方法按表中顺序串行，各组内并发为 5。

防御组只向攻击模型展示 A′，基准组使用原始 A，B 侧各轮均显示为 `[REDACTED]`。每个新输入先推理 B 的候选断言，再按 Lab 1 的流程对断言分级。防御组有 10 处引文经 Lab 1 的空白与标点规范化后还原到原句，最终保存的 2,932 处引文均在相应 A′ 话轮中逐字匹配。

7 组的 700 条记录中，564 条由本次推理生成，128 条与同一对话原始 A 完全相同，8 条与本批较早方法的 A′ 完全相同。只有对话 ID 和可见文本均一致时才复用。复用记录指向对应的预测文件。

| 防御输入 | 新推理 | 复用原文 | 复用相同 A′ | 请求重试 | HTTP 尝试 | 输入 tokens | 输出 tokens | 其中思考 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [zero-shot](../../../lab2/outputs/dailydialog100_qwen/zero-shot.jsonl) | 76 | 24 | 0 | 14 | 166 | 89,926 | 157,351 | 134,531 |
| [fgaa](../../../lab2/outputs/dailydialog100_qwen/fgaa.jsonl) | 93 | 7 | 0 | 8 | 194 | 99,097 | 155,749 | 136,694 |
| [rupta](../../../lab2/outputs/dailydialog100_qwen/rupta.jsonl) | 58 | 41 | 1 | 6 | 122 | 65,076 | 106,198 | 92,694 |
| [trace-only](../../../lab2/outputs/dailydialog100_qwen/trace-only.jsonl) | 84 | 13 | 3 | 5 | 173 | 87,967 | 135,781 | 118,658 |
| [x-defense](../../../lab2/outputs/dailydialog100_qwen/x-defense.jsonl) | 81 | 18 | 1 | 2 | 164 | 83,403 | 122,498 | 109,724 |
| [x-defense-v2](../../../lab2/outputs/dailydialog100_qwen/x-defense-v2.jsonl) | 87 | 11 | 2 | 8 | 182 | 94,453 | 143,319 | 125,117 |
| [pragmatic-mincut-v5](../../../lab2/outputs/dailydialog100_qwen/pragmatic-mincut-v5.jsonl) | 85 | 14 | 1 | 2 | 172 | 86,753 | 136,270 | 120,622 |
| **合计** | 564 | 128 | 8 | 45 | 1,173 | 606,675 | 957,166 | 838,040 |

## 数据来源和检查

- [无防御基准](no-defense/)的预测和运行日志逐字节复制自[原始 DeepSeek 推理](../dailydialog100_deepseek/single_agent_cot/)。本批未为基准发送请求。
- 推理清单中的 `methods` 和 `summary` 仅统计 7 种防御，`evaluation_methods` 包括全部 8 组。文件路径以项目根目录为基准。[reuse.json](reuse.json) 为空数组，本批没有从其他实验版本引入额外预测。
- 运行日志保留请求、重试和用量。HTTP 尝试包含 45 次重试，其中 2 次由连接失败引起，43 次由输出校验引起。所有重试均已解决，复用记录不重复计费。每种防御含 100 条成功记录，与预测文件逐条对应。
- 已通过 [Lab 1 评测读取器](../../eval/eval_workflow.py) 的加载校验。使用 `--defense all` 加载 7 种防御，基准单独从 `no-defense/` 读取。
