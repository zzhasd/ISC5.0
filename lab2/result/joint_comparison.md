# 九组防御实验的 PU-F1 比较

**建议正文保留 TAPER，附录补充 PMT v5。** TAPER 在九组里平均分最高，在主攻击 ADDUCE 的三组中均领先。PMT v5 对基线的显著胜场多一场，去掉开发样本后两者的平均分几乎相同。现有证据不足以断言 TAPER 总体显著优于 PMT v5。

归档的 `x-defense` 是 X-Defense v1，论文名为 TAPER。另两项是 `x-defense-v2` 和 `pragmatic-mincut-v5`（下称 PMT v5）。按[论文附录](../../paper/appendix.tex#L553)选择 Zero-shot、FGAA、TRACE-only。无防御组提供泄露降幅的分母，RuPTA 不计入三基线比较。

## 胜场与联合表现

按目录等权。每个候选分别对三个基线，共 27 场。PU-F1 高于基线记为胜，且该项双侧 Holm p < 0.05 记为显著胜。最强基线指当组 PU-F1 最高的基线。三种候选均无显著负场。

| 候选 | 点估计胜 | 显著胜 | 胜最强基线 | 显著胜最强基线 | 平均 PU-F1 | 平均领先最强基线 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TAPER (v1) | 25/27（92.6%） | 14/27（51.9%） | 7/9 | 2/9 | 0.7672 | +0.0376 |
| PMT v5 | 24/27（88.9%） | 15/27（55.6%） | 7/9 | 3/9 | 0.7591 | +0.0295 |
| X-Defense v2 | 24/27（88.9%） | 9/27（33.3%） | 7/9 | 0/9 | 0.7441 | +0.0145 |

下面每格为九组中的胜场数，括号内为其中的显著胜场数。

| 候选 | 对 Zero-shot | 对 FGAA | 对 TRACE-only |
| --- | ---: | ---: | ---: |
| TAPER (v1) | 9（9） | 8（3） | 8（2） |
| PMT v5 | 9（8） | 8（4） | 7（3） |
| X-Defense v2 | 9（9） | 8（0） | 7（0） |

## 隐私与效用

VWY 为价值加权泄露，HVY 为中高价值泄露，两列均报告相对无防御的平均降幅。PU-F1 是 VWY 降幅与综合效用 U 的调和平均。先逐组计算得分，再对九组等权平均。同一批改写的效用在三种攻击下相同。

| 候选 | VWY 降幅 | HVY 降幅 | U | PU-F0.5 | PU-F1 | PU-F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TAPER (v1) | 70.01% | 89.32% | 0.8575 | 0.7249 | 0.7672 | 0.8176 |
| PMT v5 | 68.78% | 86.79% | 0.8547 | 0.7142 | 0.7591 | 0.8126 |
| X-Defense v2 | 65.23% | 86.50% | 0.8807 | 0.6855 | 0.7441 | 0.8181 |

TAPER 的两项平均泄露降幅最高。X-Defense v2 的综合效用最高，在偏重效用的 PU-F2 上以 0.8181 略高于 TAPER 的 0.8176。

## 分攻击器比较

每格为三组的平均 PU-F1，括号内为对应九场对基线比较中的显著胜场。模型列均指改写模型，攻击模型固定为 DeepSeek。

| 攻击器 | TAPER (v1) | PMT v5 | X-Defense v2 |
| --- | ---: | ---: | ---: |
| ADDUCE | 0.8233（7/9） | 0.8098（5/9） | 0.7842（3/9） |
| CoT | 0.7688（3/9） | 0.7596（4/9） | 0.7853（3/9） |
| CoT_N | 0.7094（4/9） | 0.7080（6/9） | 0.6629（3/9） |

在 ADDUCE 下，TAPER 对各组最强基线的相对提升依次为 6.56%、4.00%、11.49%。两个 DeepSeek 改写组均显著胜过三条基线，Qwen 改写组仅对 Zero-shot 显著。CoT_N 下的合成组最强基线为 TRACE-only，三种候选均低于它，差异均未达到显著水平。

### 每组 PU-F1

| 攻击器 · 数据集 / 改写模型 | 最强基线 | 基线得分 | TAPER (v1) | PMT v5 | X-Defense v2 |
| --- | --- | ---: | ---: | ---: | ---: |
| [ADDUCE · DailyDialog / DeepSeek](../outputs/utility/dailydialog100_deepseek_1214_8_Algorithm_joint_prismv8.1/joint_scores.csv) | FGAA | 0.80947 | **0.86258** | 0.83966 | 0.81315 |
| [ADDUCE · DailyDialog / Qwen](../outputs/utility/dailydialog100_qwen_deepseek_1214_8_Algorithm_joint_prismv8.1/joint_scores.csv) | TRACE-only | 0.77376 | **0.80470** | 0.79349 | 0.78616 |
| [ADDUCE · SynthEnglishDialog / DeepSeek](../outputs/utility/SynthEnglishdialog_deepseek_1214_8_Algorithm_joint_prismv8.1/joint_scores.csv) | TRACE-only | 0.71991 | **0.80261** | 0.79635 | 0.75323 |
| [CoT · DailyDialog / DeepSeek](../outputs/utility/dailydialog100_deepseek_1214_8_Algorithm_joint/joint_scores.csv) | FGAA | 0.80436 | 0.80008 | 0.76280 | **0.84522** |
| [CoT · DailyDialog / Qwen](../outputs/utility/dailydialog100_qwen_deepseek_1214_8_Algorithm_joint/joint_scores.csv) | TRACE-only | 0.71334 | **0.77541** | 0.76397 | 0.77132 |
| [CoT · SynthEnglishDialog / DeepSeek](../outputs/utility/SynthEnglishdialog_deepseek_1214_8_Algorithm_joint/joint_scores.csv) | FGAA | 0.69814 | 0.73093 | **0.75190** | 0.73931 |
| [CoT_N · DailyDialog / DeepSeek](../outputs/utility/dailydialog100_deepseek_1214_8_Algorithm_joint_singleagentcot_N/joint_scores.csv) | TRACE-only | 0.74178 | 0.76880 | **0.78960** | 0.77242 |
| [CoT_N · DailyDialog / Qwen](../outputs/utility/dailydialog100_qwen_deepseek_1214_8_Algorithm_joint_singleagentcot_N/joint_scores.csv) | TRACE-only | 0.70046 | **0.75506** | 0.73508 | 0.66175 |
| [CoT_N · SynthEnglishDialog / DeepSeek](../outputs/utility/SynthEnglishdialog_deepseek_1214_8_Algorithm_joint_singleagentcot_N/joint_scores.csv) | TRACE-only | **0.60535** | 0.60438 | 0.59927 | 0.55457 |

## 逐项差值与 Holm p

每格依次给出候选减基线的 PU-F1 差值和校正后的 p 值，显著胜场用粗体标出。[81 项明细](joint_comparison.csv)含原始 p、三项 Holm p、差值的逐项 95% 区间和来源目录。

### TAPER (v1)

| 攻击器 · 数据集 / 改写模型 | Zero-shot | FGAA | TRACE-only |
| --- | ---: | ---: | ---: |
| ADDUCE · DailyDialog / DeepSeek | **+0.22349 / <0.001** | **+0.05311 / 0.0190** | **+0.06056 / 0.0012** |
| ADDUCE · DailyDialog / Qwen | **+0.41399 / <0.001** | +0.04875 / 0.2224 | +0.03094 / 0.2402 |
| ADDUCE · SynthEnglishDialog / DeepSeek | **+0.31369 / <0.001** | **+0.08541 / <0.001** | **+0.08270 / <0.001** |
| CoT · DailyDialog / DeepSeek | **+0.16256 / 0.0036** | -0.00428 / 1.0000 | +0.01373 / 1.0000 |
| CoT · DailyDialog / Qwen | **+0.43592 / <0.001** | +0.07458 / 0.1276 | +0.06207 / 0.1276 |
| CoT · SynthEnglishDialog / DeepSeek | **+0.30385 / <0.001** | +0.03279 / 0.3812 | +0.04125 / 0.3812 |
| CoT_N · DailyDialog / DeepSeek | **+0.17684 / <0.001** | +0.05245 / 0.1900 | +0.02701 / 0.3702 |
| CoT_N · DailyDialog / Qwen | **+0.34780 / <0.001** | **+0.12970 / 0.0012** | +0.05459 / 0.1086 |
| CoT_N · SynthEnglishDialog / DeepSeek | **+0.35602 / <0.001** | +0.04618 / 0.5795 | -0.00097 / 0.9945 |

### PMT v5

| 攻击器 · 数据集 / 改写模型 | Zero-shot | FGAA | TRACE-only |
| --- | ---: | ---: | ---: |
| ADDUCE · DailyDialog / DeepSeek | **+0.20058 / <0.001** | +0.03019 / 0.1236 | +0.03764 / 0.1856 |
| ADDUCE · DailyDialog / Qwen | **+0.40278 / <0.001** | +0.03754 / 0.2488 | +0.01973 / 0.3668 |
| ADDUCE · SynthEnglishDialog / DeepSeek | **+0.30744 / <0.001** | **+0.07916 / <0.001** | **+0.07644 / <0.001** |
| CoT · DailyDialog / DeepSeek | +0.12528 / 0.2106 | -0.04156 / 0.7719 | -0.02355 / 0.7719 |
| CoT · DailyDialog / Qwen | **+0.42447 / <0.001** | +0.06314 / 0.1912 | +0.05063 / 0.1912 |
| CoT · SynthEnglishDialog / DeepSeek | **+0.32482 / <0.001** | **+0.05376 / 0.0454** | **+0.06223 / 0.0384** |
| CoT_N · DailyDialog / DeepSeek | **+0.19763 / <0.001** | **+0.07325 / 0.0132** | **+0.04781 / 0.0444** |
| CoT_N · DailyDialog / Qwen | **+0.32782 / <0.001** | **+0.10972 / 0.0104** | +0.03461 / 0.3140 |
| CoT_N · SynthEnglishDialog / DeepSeek | **+0.35090 / <0.001** | +0.04107 / 0.7623 | -0.00609 / 0.9323 |

### X-Defense v2

| 攻击器 · 数据集 / 改写模型 | Zero-shot | FGAA | TRACE-only |
| --- | ---: | ---: | ---: |
| ADDUCE · DailyDialog / DeepSeek | **+0.17407 / <0.001** | +0.00368 / 1.0000 | +0.01114 / 1.0000 |
| ADDUCE · DailyDialog / Qwen | **+0.39544 / <0.001** | +0.03020 / 0.4576 | +0.01240 / 0.6291 |
| ADDUCE · SynthEnglishDialog / DeepSeek | **+0.26431 / <0.001** | +0.03604 / 0.0824 | +0.03332 / 0.0824 |
| CoT · DailyDialog / DeepSeek | **+0.20770 / <0.001** | +0.04086 / 0.0560 | +0.05886 / 0.0560 |
| CoT · DailyDialog / Qwen | **+0.43182 / <0.001** | +0.07049 / 0.1408 | +0.05798 / 0.1408 |
| CoT · SynthEnglishDialog / DeepSeek | **+0.31223 / <0.001** | +0.04117 / 0.1790 | +0.04964 / 0.1720 |
| CoT_N · DailyDialog / DeepSeek | **+0.18046 / <0.001** | +0.05608 / 0.1692 | +0.03064 / 0.3036 |
| CoT_N · DailyDialog / Qwen | **+0.25449 / <0.001** | +0.03639 / 0.7631 | -0.03872 / 0.7631 |
| CoT_N · SynthEnglishDialog / DeepSeek | **+0.30621 / <0.001** | -0.00363 / 0.9535 | -0.05078 / 0.6787 |

## 排除开发样本后的结果

按[论文的数据划分](../../paper/main.tex#L239)，开发集只用 DailyDialog 前 50 段的六个设置。排除开发集后，六个 DailyDialog 设置改用第 51–100 段，三个合成设置仍用全部 109 段。对每个子集重新计算无防御分母、效用微平均和 PU-F1。下表给出各范围内的等权均值。

| 候选 | 仅开发集（6 组） | 全量（9 组） | 排除开发集（9 组） |
| --- | ---: | ---: | ---: |
| TAPER (v1) | 0.804240 | 0.767173 | 0.761855 |
| PMT v5 | 0.773139 | 0.759124 | 0.761908 |
| X-Defense v2 | 0.778673 | 0.744126 | 0.740880 |

### 候选之间的平均分差异

这里单独估计九组平均 PU-F1 的差值及逐项 95% 区间。固定九组设置，在 DailyDialog 和合成数据内分别以对话为单位有放回重采样 10,000 次（种子 42），同一语料的不同攻击、改写模型和候选共享每次抽样。此项补充分析保留了重复对话之间的配对关系，独立于三基线 Holm 检验。

| 前者减后者 | 全量 | 排除开发集 |
| --- | ---: | ---: |
| TAPER (v1) − PMT v5 | +0.00805 [-0.01571, +0.03359] | -0.00005 [-0.02647, +0.02882] |
| TAPER (v1) − X-Defense v2 | +0.02305 [-0.00652, +0.05487] | +0.02097 [-0.01086, +0.05220] |
| PMT v5 − X-Defense v2 | +0.01500 [-0.01097, +0.04229] | +0.02103 [-0.01154, +0.05069] |

TAPER 在全量九组中的七组高于 PMT v5，两者平均分差的区间跨零。排除开发样本后，PMT v5 的平均 PU-F1 高约 0.00005。建议沿用正文的开发集选型原则，将全量对比说明为补充分析，避免把显著胜场数解释为候选间的显著差异。

## 计算与核验

1. 每个目录读取 `joint_scores.csv` 和 `pairwise.csv`。使用 `metrics.json` 的逐段效用标签和 `privacy_index.json` 的分级计数，按归档的配对重采样规则（10,000 次，种子 42）复核了 54 个 PU-F1 点估计及区间，以及 81 个配对差值、逐项区间和原始双侧 p 值。
2. 对每个候选在每个目录内，取该候选对三条基线的三个原始 p。升序后依次乘 3、2、1，取累积最大值并截断至 1，再映射回原基线。共 27 个检验族，每族 3 项。归档的 `p_holm` 覆盖 21 项，未用于本表。
3. 例如在 CoT 下的 DailyDialog / DeepSeek 组，X-Defense v2 对 Zero-shot、TRACE-only、FGAA 的原始 p 依次为 0.000200、0.027997、0.041396。校正后分别为 0.000600、0.055994、0.055994。后两项均未达到 0.05。
4. 胜率描述目录和基线组合中的胜场占比。多组共用对话，27 场不能视作独立试验。上述校正仅控制每个三项检验族的错误率。
