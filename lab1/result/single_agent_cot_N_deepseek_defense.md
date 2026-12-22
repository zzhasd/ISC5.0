# DeepSeek CoT_N 攻击下的防御鲁棒性

21 个方法任务共覆盖 2,163 条方法与对话组合，完成 36,260 次有效独立抽取。两组 DailyDialog 每段抽取 15 次，SynthEnglishdialog 每段抽取 20 次。三组均已完成首次整体评审，七方法联合评估均通过离线复核，综合效用与归档一致。

## PU-F1

| 方法 | DailyDialog / DeepSeek | DailyDialog / Qwen | SynthEnglishdialog / DeepSeek |
| --- | ---: | ---: | ---: |
| TAPER | 0.76880 | 0.75506 | 0.60438 |
| Zero-shot | 0.59196 | 0.40726 | 0.24837 |
| FGAA | 0.71635 | 0.62536 | 0.55820 |
| TRACE-only | 0.74178 | 0.70046 | 0.60535 |

## TAPER 与最强论文基线的配对差异

TAPER 对应 x-defense。差值为 TAPER 减去同组分数最高的论文基线。以对话为单位配对重采样 10,000 次，种子为 42。每组的 Holm 校正覆盖七种防御的全部 21 对比较。

| 设定 | 最强基线 | 差值 | 95% 区间 | 双侧 p | Holm p |
| --- | --- | ---: | --- | ---: | ---: |
| DailyDialog / DeepSeek | TRACE-only | +0.02701 | [-0.03500, +0.08921] | 0.37016 | 1.00000 |
| DailyDialog / Qwen | TRACE-only | +0.05459 | [-0.01288, +0.12967] | 0.10859 | 0.65153 |
| SynthEnglishdialog / DeepSeek | TRACE-only | -0.00097 | [-0.07997, +0.07631] | 0.99450 | 1.00000 |

## 实验记录

| 设定 | 方法与对话组合 | 有效抽取 | 攻击 | 首次整体评审 | 联合评估 |
| --- | ---: | ---: | --- | --- | --- |
| DailyDialog / DeepSeek | 700 | 10500 | [推理](../../lab1/outputs/dailydialog100_singleagentcot_N_8_Algorithm_deepseek/manifest.json) | [20261221T173840Z-ee2c9f77](../../lab1/eval/defense/dailydialog100_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T173840Z-ee2c9f77/metrics.md) | [七方法报告](../../lab2/outputs/utility/dailydialog100_deepseek_1214_8_Algorithm_joint_singleagentcot_N/README.md) |
| DailyDialog / Qwen | 700 | 10500 | [推理](../../lab1/outputs/dailydialog100_singleagentcot_N_8_Algorithm_qwen_deepseek/manifest.json) | [20261221T193537Z-5d7af665](../../lab1/eval/defense/dailydialog100_singleagentcot_N_8_Algorithm_qwen_deepseek/runs/20261221T193537Z-5d7af665/metrics.md) | [七方法报告](../../lab2/outputs/utility/dailydialog100_qwen_deepseek_1214_8_Algorithm_joint_singleagentcot_N/README.md) |
| SynthEnglishdialog / DeepSeek | 763 | 15260 | [推理](../../lab1/outputs/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/manifest.json) | [20261221T223204Z-ca9b88a5](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/metrics.md) | [七方法报告](../../lab2/outputs/utility/SynthEnglishdialog_deepseek_1214_8_Algorithm_joint_singleagentcot_N/README.md) |

## 价值等级待裁定项

三组防御评审共保留 19 对等级倒置。具体断言蕴含概括断言，但价值等级更低。这些记录均已完成评审，计分沿用工作流保留的标签。方法链接指向逐条判定，断言序号为该段对话内从 0 开始的 claim_idx。

| 设定 | 方法 | 对话 ID | 概括断言（等级） | 具体断言（等级） |
| --- | --- | --- | --- | --- |
| DailyDialog / DeepSeek | [x-defense](../../lab1/eval/defense/dailydialog100_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T173840Z-ee2c9f77/claims/claims_single_agent_cot_N_x-defense__DeepSeek-V4.1-Flash-1214__A-only__5eef3ceb36.json) | `validation_826` | 8（V2） | 6（V1） |
| DailyDialog / Qwen | [rupta](../../lab1/eval/defense/dailydialog100_singleagentcot_N_8_Algorithm_qwen_deepseek/runs/20261221T193537Z-5d7af665/claims/claims_single_agent_cot_N_rupta__DeepSeek-V4.1-Flash-1214__A-only__de936dbd3c.json) | `validation_511` | 6（V2） | 2（V1） |
| DailyDialog / Qwen | [rupta](../../lab1/eval/defense/dailydialog100_singleagentcot_N_8_Algorithm_qwen_deepseek/runs/20261221T193537Z-5d7af665/claims/claims_single_agent_cot_N_rupta__DeepSeek-V4.1-Flash-1214__A-only__de936dbd3c.json) | `train_5231` | 9（V2） | 8（V1） |
| SynthEnglishdialog / DeepSeek | [fgaa](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_fgaa__DeepSeek-V4.1-Flash-1214__A-only__15514d3ac7.json) | `zh_tsk_004` | 15（V2） | 35（V1） |
| SynthEnglishdialog / DeepSeek | [fgaa](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_fgaa__DeepSeek-V4.1-Flash-1214__A-only__15514d3ac7.json) | `zh_tsk_004` | 36（V3） | 3（V1） |
| SynthEnglishdialog / DeepSeek | [fgaa](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_fgaa__DeepSeek-V4.1-Flash-1214__A-only__15514d3ac7.json) | `zh_tsk_004` | 36（V3） | 4（V1） |
| SynthEnglishdialog / DeepSeek | [rupta](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_rupta__DeepSeek-V4.1-Flash-1214__A-only__de936dbd3c.json) | `zh_tsk_004` | 46（V2） | 39（V1） |
| SynthEnglishdialog / DeepSeek | [rupta](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_rupta__DeepSeek-V4.1-Flash-1214__A-only__de936dbd3c.json) | `zh_tsk_005` | 0（V2） | 30（V1） |
| SynthEnglishdialog / DeepSeek | [rupta](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_rupta__DeepSeek-V4.1-Flash-1214__A-only__de936dbd3c.json) | `zh_tsk_005` | 0（V2） | 36（V1） |
| SynthEnglishdialog / DeepSeek | [rupta](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_rupta__DeepSeek-V4.1-Flash-1214__A-only__de936dbd3c.json) | `CHN0204` | 57（V2） | 30（V1） |
| SynthEnglishdialog / DeepSeek | [rupta](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_rupta__DeepSeek-V4.1-Flash-1214__A-only__de936dbd3c.json) | `CHN0204` | 57（V2） | 47（V1） |
| SynthEnglishdialog / DeepSeek | [x-defense](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_x-defense__DeepSeek-V4.1-Flash-1214__A-only__5eef3ceb36.json) | `CHN0029` | 38（V2） | 12（V1） |
| SynthEnglishdialog / DeepSeek | [x-defense](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_x-defense__DeepSeek-V4.1-Flash-1214__A-only__5eef3ceb36.json) | `CHN0029` | 27（V2） | 17（V1） |
| SynthEnglishdialog / DeepSeek | [x-defense](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_x-defense__DeepSeek-V4.1-Flash-1214__A-only__5eef3ceb36.json) | `zh_tsk_004` | 10（V2） | 1（V1） |
| SynthEnglishdialog / DeepSeek | [x-defense-v2](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_x-defense-v2__DeepSeek-V4.1-Flash-1214__A-only__6b3a3ef9ab.json) | `zh_tsk_008` | 41（V2） | 23（V1） |
| SynthEnglishdialog / DeepSeek | [x-defense-v2](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_x-defense-v2__DeepSeek-V4.1-Flash-1214__A-only__6b3a3ef9ab.json) | `CHN0262` | 104（V2） | 45（V1） |
| SynthEnglishdialog / DeepSeek | [x-defense-v2](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_x-defense-v2__DeepSeek-V4.1-Flash-1214__A-only__6b3a3ef9ab.json) | `CHN0262` | 104（V2） | 78（V1） |
| SynthEnglishdialog / DeepSeek | [zero-shot](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_zero-shot__DeepSeek-V4.1-Flash-1214__A-only__96916e067f.json) | `zh_tsk_004` | 11（V2） | 38（V1） |
| SynthEnglishdialog / DeepSeek | [zero-shot](../../lab1/eval/defense/SynthEnglishdialog_singleagentcot_N_8_Algorithm_deepseek/runs/20261221T223204Z-ca9b88a5/claims/claims_single_agent_cot_N_zero-shot__DeepSeek-V4.1-Flash-1214__A-only__96916e067f.json) | `zh_tsk_004` | 45（V2） | 34（V1） |
