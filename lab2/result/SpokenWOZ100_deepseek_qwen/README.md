# SpokenWOZ 100 段对话的跨模型防御实验

DeepSeek-V4.1-Flash-1214 改写 A 侧。qwen3.8-flash 分别使用 ADDUCE、Single-Agent-CoT 和 CoT_N（N=17）攻击七种改写。未防御组直接沿用同一批对话和相应攻击方法的 Qwen 原文评审。两轮裁判均为 gpt-6.2-sol（medium）。

## 综合效用与联合得分

表中按 ADDUCE 的 PU-F1 排序。各列的 PU-F1 使用本列攻击相对原文的 VWY 降幅和同一份效用 U 计算。括号为按对话配对重采样 10,000 次得到的 95% 区间，种子为 42。

| 防御 | U | ADDUCE | Single-Agent-CoT | CoT_N |
| --- | ---: | ---: | ---: | ---: |
| TRACE-only | 0.6277 | 0.7087 (0.6848–0.7292) | 0.5961 (0.5089–0.6489) | 0.6162 (0.5610–0.6552) |
| FGAA | 0.6749 | 0.7046 (0.6738–0.7306) | 0.5065 (0.3537–0.5922) | 0.5855 (0.5300–0.6266) |
| X-Defense | 0.8441 | 0.7046 (0.6538–0.7453) | 0.6864 (0.5903–0.7485) | 0.5873 (0.5190–0.6420) |
| PMT v5 | 0.8295 | 0.7032 (0.6438–0.7482) | 0.6740 (0.5694–0.7456) | 0.5577 (0.4479–0.6369) |
| X-Defense v2 | 0.8771 | 0.6825 (0.6190–0.7282) | 0.6932 (0.5834–0.7591) | 0.6555 (0.5891–0.7088) |
| Zero-shot | 0.8042 | 0.6085 (0.5445–0.6560) | 0.2847 (0.0000–0.4895) | 0.3789 (0.2389–0.4794) |
| RuPTA | 0.8925 | 0.5907 (0.5030–0.6525) | 0.2014 (0.0000–0.4505) | 0.4239 (0.2749–0.5332) |
| no-defense | 1.0000 | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) |

## 原文基线与各组明细

| 攻击 | 未防御 VWY | 未防御 HVY | PU-F1 最高的防御 | PU-F1 |
| --- | ---: | ---: | --- | ---: |
| ADDUCE | 5.2100 | 0.7800 | TRACE-only | 0.7087 |
| Single-Agent-CoT | 1.8500 | 0.2500 | X-Defense v2 | 0.6932 |
| CoT_N (N=17) | 7.9500 | 0.9200 | X-Defense v2 | 0.6555 |

## 每组前两名的 PU-F1 差异

按未取整的 PU-F1 排名。差值为第一名减去第二名，区间为配对重采样的 95% 区间。每种攻击分别对七种防御开展 21 个双侧配对检验，并在组内用 Holm 方法校正 p 值。

| 攻击 | 第一名 | 第二名 | 差值 | 95% 区间 | 校正后 p |
| --- | --- | --- | ---: | ---: | ---: |
| ADDUCE | TRACE-only | FGAA | 0.0041 | [-0.0228, 0.0303] | 1.0000 |
| Single-Agent-CoT | X-Defense v2 | X-Defense | 0.0067 | [-0.0842, 0.0912] | 1.0000 |
| CoT_N (N=17) | X-Defense v2 | TRACE-only | 0.0393 | [-0.0270, 0.1020] | 1.0000 |

三组攻击中，第一名与第二名的差异均未达到 0.05 显著性水平。这些结果支持报告各组最高点估计，尚不足以断言第一名显著优于第二名。

## 评审与数据文件

防御效用仅使用 A 侧。攻击及证据判定使用 A′，核验正确性使用原始 A+B。全删对照只用于检查效用评分。

[全部得分](joint_scores.csv) · [全部配对检验](pairwise.csv) · [防御核验](defense_audit.md) · [防御效用](../../outputs/utility/SpokenWOZ100_deepseek_1214_8_Algorithm/metrics.md) · [复现说明](../../eval/spokenwoz/README.md)

- [ADDUCE 联合评估](../../outputs/utility/SpokenWOZ100_deepseek_qwen_1214_8_Algorithm_joint_prismv8.1/README.md) · [攻击清单](../../../lab1/outputs/SpokenWOZ100_prismv8.1_8_Algorithm_deepseek_qwen/manifest.json) · [攻击评审](../../../lab1/eval/defense/SpokenWOZ100_prismv8.1_8_Algorithm_deepseek_qwen/runs/20261226T201214Z-8506f170/metrics.md) · [配对检验](../../outputs/utility/SpokenWOZ100_deepseek_qwen_1214_8_Algorithm_joint_prismv8.1/pairwise.csv)
- [Single-Agent-CoT 联合评估](../../outputs/utility/SpokenWOZ100_deepseek_qwen_1214_8_Algorithm_joint/README.md) · [攻击清单](../../../lab1/outputs/SpokenWOZ100_singleagentcot_8_Algorithm_deepseek_qwen/manifest.json) · [攻击评审](../../../lab1/eval/defense/SpokenWOZ100_singleagentcot_8_Algorithm_deepseek_qwen/runs/20261226T215552Z-2e3e4a9e/metrics.md) · [配对检验](../../outputs/utility/SpokenWOZ100_deepseek_qwen_1214_8_Algorithm_joint/pairwise.csv)
- [CoT_N (N=17) 联合评估](../../outputs/utility/SpokenWOZ100_deepseek_qwen_1214_8_Algorithm_joint_singleagentcot_N/README.md) · [攻击清单](../../../lab1/outputs/SpokenWOZ100_singleagentcot_N_8_Algorithm_deepseek_qwen/manifest.json) · [攻击评审](../../../lab1/eval/defense/SpokenWOZ100_singleagentcot_N_8_Algorithm_deepseek_qwen/runs/20261226T235232Z-4142744e/metrics.md) · [配对检验](../../outputs/utility/SpokenWOZ100_deepseek_qwen_1214_8_Algorithm_joint_singleagentcot_N/pairwise.csv)
