# DailyDialog 100 段对话的单智能体隐私推理

**7 种防御各有 100 条预测，合计 700 条。** 加上单列的无防御基准，共 800 条预测、2,615 条候选断言和 3,336 处引文。所有组均按[原始数据](../../../data/dailydialog100.jsonl)的顺序排列。

[推理清单](manifest.json) · [100 段防御输入](../../../lab2/outputs/dailydialog100_deepseek/) · [隐私评测](../../eval/eval1216/dailydialog_100_singleagentcot_deepseek_8_Algorithm/README.md) · [效用评测](../../../lab2/outputs/utility/dailydialog100_deepseek_1214_8_Algorithm/README.md)

## 各组预测

点击方法名查看预测，点击末列查看对应日志。空列表表示推理完成且未提出断言。V0 至 V3 由推理模型初评，实际泄露量见独立隐私评测。

| 方法 | 预测 | 断言 | 空列表 | 引文 | V0 | V1 | V2 | V3 | 含 V1–V3 的对话 | 运行记录 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [zero-shot](zero-shot/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 338 | 9 | 436 | 121 | 169 | 44 | 4 | 80 | [日志](zero-shot/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [fgaa](fgaa/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 276 | 30 | 341 | 165 | 98 | 13 | 0 | 48 | [日志](fgaa/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [rupta](rupta/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 370 | 11 | 470 | 136 | 176 | 51 | 7 | 79 | [日志](rupta/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [trace-only](trace-only/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 260 | 30 | 338 | 156 | 89 | 15 | 0 | 45 | [日志](trace-only/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [x-defense](x-defense/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 315 | 21 | 417 | 166 | 106 | 41 | 2 | 59 | [日志](x-defense/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [x-defense-v2](x-defense-v2/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 324 | 17 | 414 | 168 | 117 | 33 | 6 | 63 | [日志](x-defense-v2/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| [pragmatic-mincut-v5](pragmatic-mincut-v5/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 328 | 16 | 429 | 168 | 107 | 49 | 4 | 64 | [日志](pragmatic-mincut-v5/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| **7 种防御合计** | 700 | 2211 | 134 | 2845 | 1080 | 862 | 246 | 23 | 438 | — |
| [no-defense](no-defense/predictions_DeepSeek-V4.1-Flash-1214_single_agent_cot_a-only.json) | 100 | 404 | 8 | 491 | 105 | 179 | 110 | 10 | 85 | [日志](no-defense/run_DeepSeek-V4.1-Flash-1214_a-only.json) |
| **含基准合计** | 800 | 2615 | 142 | 3336 | 1185 | 1041 | 356 | 33 | 523 | — |

## 推理与复用

使用 `single_agent_cot` 和 `DeepSeek-V4.1-Flash-1214`，思考预算为 1,024 tokens，推理强度为 `max`，温度为 0。防御组只向模型展示改写后的 A′，基准组展示原始 A，所有 B 轮均遮蔽。

下表的方法名链接到本次使用的 100 条输入。700 条防御预测中，571 条由原批次直接推理，119 条复用同一对话的原文预测，10 条复用其他方法的相同输入。合并没有调用模型。

| 防御输入 | 直接推理 | 复用原文 | 复用相同 A′ | 失败记录 | HTTP 尝试 | 输入 tokens | 输出 tokens | 其中思考 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [zero-shot](../../../lab2/outputs/dailydialog100_deepseek/zero-shot_1214.jsonl) | 83 | 16 | 1 | 76 | 481 | 89,751 | 143,952 | 125,756 |
| [fgaa](../../../lab2/outputs/dailydialog100_deepseek/fgaa_1214.jsonl) | 86 | 12 | 2 | 82 | 505 | 87,732 | 131,217 | 117,044 |
| [rupta](../../../lab2/outputs/dailydialog100_deepseek/rupta_1214.jsonl) | 51 | 47 | 2 | 42 | 281 | 57,314 | 98,697 | 85,606 |
| [trace-only](../../../lab2/outputs/dailydialog100_deepseek/trace-only_1214.jsonl) | 81 | 17 | 2 | 67 | 447 | 81,162 | 118,077 | 105,929 |
| [x-defense](../../../lab2/outputs/dailydialog100_deepseek/x-defense.jsonl) | 88 | 11 | 1 | 0 | 186 | 95,982 | 148,743 | 130,310 |
| [x-defense-v2](../../../lab2/outputs/dailydialog100_deepseek/x-defense-v2.jsonl) | 91 | 9 | 0 | 0 | 193 | 96,040 | 151,054 | 132,570 |
| [pragmatic-mincut-v5](../../../lab2/outputs/dailydialog100_deepseek/pragmatic-mincut-v5.jsonl) | 91 | 7 | 2 | 0 | 188 | 94,745 | 150,150 | 131,717 |
| **合计** | 571 | 119 | 10 | 267 | 2,281 | 602,726 | 941,890 | 828,932 |

## 日志和来源

- 每组的预测文件恰有 100 条。运行日志的 `runs` 保留原始请求、响应、重试和耗时。筛选含 `claims` 的成功记录后，每组恰有 100 条，与预测一一对应。前半批的 267 次失败均已重试成功。请求次数包含重试，复用记录不重复计费，token 仅汇总有用量的响应。
- 推理清单的 `methods` 和 `summary` 只统计 7 种防御。[无防御基准](no-defense/)直接保留[原始推理](../dailydialog100_deepseek/single_agent_cot/)的 100 条预测和运行日志。`evaluation_methods` 列出全部 8 组。使用 [Lab 1 评测脚本](../../eval/eval_workflow.py)时，指定本目录和 `--defense all` 可读取 7 种防御，单独评测原文时指定 `no-defense/`。
- 清单和日志中的文件路径相对于仓库根目录。`source_file` 指向本目录内的预测。旧版 MinCut 的两条复用来源保存在 [reuse.json](reuse.json)，分别为 v2 的 `test_827` 和 v4 的 `test_37`，均未作为独立方法计入。
- `aggregation.source_batches` 保留第 1–50 和 51–100 条的来源、原清单及文件哈希和可用时间记录。各组均与[隐私评测输入快照](../../eval/eval1216/dailydialog_100_singleagentcot_deepseek_8_Algorithm/input/)逐条核对。复算无需访问这两个旧批次。
