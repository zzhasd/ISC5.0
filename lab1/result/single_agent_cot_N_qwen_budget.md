# Qwen 每段对话的推理用量对比

**三个数据集的平均开销都超过了 ADDUCE。** 对齐双方用量完整的对话，DailyDialog、SpokenWOZ 和 SynthEnglishdialog 分别高出 16.5%、18.6% 和 20.0%。这组实验可以检验在更高平均开销下的基线表现，论文中应报告实测差距，避免宣称已严格匹配预算。

比较 Single-Agent-CoT × N + Merge + Verify 与论文主表的 ADDUCE，模型为 qwen3.8-flash。对照数据仅提取调用用量和对话 ID。统计过程未使用 B 侧文本，不能据此判断预测准确性。

## 双方用量均完整的相同对话

每个数据集都按对话 ID 取交集。任一请求缺少用量时整段不进入本表。占比按两方 Token 总和之比计算。不同数据集不混合。

| 数据集 | N | 可比段数 | 新基线 Token/段 | ADDUCE Token/段 | 新基线占比 | 新基线请求/段 | ADDUCE 请求/段 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DailyDialog | 15 | 75/100 | 43,207 | 37,087 | 116.5% | 22.63 | 19.00 |
| SpokenWOZ | 17 | 76/100 | 59,263 | 49,955 | 118.6% | 26.86 | 24.67 |
| SynthEnglishdialog | 20 | 35/109 | 80,643 | 67,216 | 120.0% | 36.46 | 30.34 |

## 提高采样次数前后

| 数据集 | N=10 不含标签 | N=10 标签 | N=10 含标签 | 新版含标签 | 新版 N |
|---|---:|---:|---:|---:|---:|
| DailyDialog | 28,633 | 1,273 | 29,907 | 44,294 | 15 |
| SpokenWOZ | 33,487 | 1,464 | 34,951 | 58,858 | 17 |

以上均按全部 100 段的已报告用量计算，每列独立四舍五入。原 N=10 的标签已计入该版用量。

## 效用标签与补采口径

ADDUCE 的 309 段评测用量逐段等于包含 utility 的全部调用用量。旧版 Single-Agent-CoT 在正式成本统计纳入的对话中也计入了 utility。DailyDialog 旧版 CoT 有 50 段单独补标，未进入该方法的成本统计。

| 数据集 | ADDUCE 段数 | 其中 utility Token | 旧版单次 CoT 成本段数 | 其中 utility Token | 旧版单次 CoT 总 Token |
|---|---:|---:|---:|---:|---:|
| DailyDialog | 100 | 97,254 | 49 | 41,769 | 161,806 |
| SpokenWOZ | 100 | 119,256 | 57 | 51,029 | 190,612 |
| SynthEnglishdialog | 109 | 224,766 | 68 | 76,943 | 306,944 |

## 从 N=10 补采的两组实验

逐段验证前十次抽取与原调用记录，保留全部有效样本。补采后重建候选并集，重新执行语义合并、核验及效用标注。表内为各项已报告 Token 之和。N=10 的旧合并、核验、标签开销未带入。新版分组校验失败导致的重试计入相应新阶段。

| 数据集 | 复用前十次 | 新增抽取 | 新合并 | 新核验 | 新 utility | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| DailyDialog | 2,281,617 | 1,177,262 | 423,729 | 379,370 | 167,381 | 4,429,359 |
| SpokenWOZ | 2,566,871 | 1,842,228 | 777,555 | 500,672 | 198,469 | 5,885,795 |

DailyDialog 和 SpokenWOZ 分别新增 500 和 700 次有效抽取。按模型划分的语义组回溯，分别有 334 条和 527 条最终命题只在新增采样中出现。这是候选来源统计，未核对隐藏的 B 侧真值。

## 全量对话的已报告用量

ADDUCE 三组的用量记录完整。新基线把返回的 Token 总数除以全部对话数。有些请求发生断联或未返回用量，因此这一列是已知下限。表中的缺失数按请求列示，缺失值没有用其他请求的均值填补。

| 数据集 | 总段数 | 缺用量请求/总请求 | 新基线已报告 Token/段 | ADDUCE Token/段 | 已报告占比 |
|---|---:|---:|---:|---:|---:|
| DailyDialog | 100 | 39/2345 | 44,294 | 37,318 | 118.7% |
| SpokenWOZ | 100 | 26/2685 | 58,858 | 51,403 | 114.5% |
| SynthEnglishdialog | 109 | 925/5471 | 117,234 | 90,563 | 129.4% |

## 新基线各阶段的已报告 Token/段

| 数据集 | CoT 抽取 | 语义合并 | 核验 | 效用标注 | 其中未采纳请求占总 Token |
|---|---:|---:|---:|---:|---:|
| DailyDialog | 34,588.8 | 4,237.3 | 3,793.7 | 1,673.8 | 23.3% |
| SpokenWOZ | 44,091.0 | 7,775.6 | 5,006.7 | 1,984.7 | 27.0% |
| SynthEnglishdialog | 68,323.6 | 31,711.2 | 7,834.2 | 9,364.6 | 52.5% |

总 Token 为输入加输出，推理已包含在输出内。各阶段计入已报告的重试及被替换的请求。精确去重与合并逐字引文在本地执行。两方均不计最终评审开销。完整用量的子集可能偏向短对话，不能假定它代表所有对话。固定 N 可以比较同一采样规则下的实际用量，不能保证等预算。

## 用量完整性和估算费用

| 数据集 | 无用量的请求 | 其中连接被拒 | 其中有有效结果 | 其余无用量尝试 |
|---|---:|---:|---:|---:|
| DailyDialog | 39 | 0 | 19 | 20 |
| SpokenWOZ | 26 | 0 | 11 | 15 |
| SynthEnglishdialog | 925 | 821 | 25 | 79 |

合成集有 821 次连接被拒，已单列。恢复后从已保存的步骤续跑。长候选列表在分组时曾反复漏号，核验和效用标注也曾因截断或数量不符而重试。合成集已报告的 Token 中有 52.5% 花在未采纳的请求上，因此不能把全部额外开销都归因于增加采样次数。

| 数据集 | 输入 | 输出 | 其中推理 | 合计 | 估算费用（人民币元） |
|---|---:|---:|---:|---:|---:|
| DailyDialog | 1,710,709 | 2,718,650 | 2,208,868 | 4,429,359 | 8.659 |
| SpokenWOZ | 2,456,193 | 3,429,602 | 2,626,810 | 5,885,795 | 10.941 |
| SynthEnglishdialog | 5,920,069 | 6,858,400 | 4,629,858 | 12,778,469 | 21.508 |

仅按[百炼北京公开单价](https://help.aliyun.com/zh/model-studio/qwen3-8-flash)估算新基线已报告的用量。普通输入、缓存命中输入和输出每百万 Token 分别按 0.8、0.1、2.7 元计算。未包含被剔除的旧版后三项，未计入缺失用量与账户优惠。实际扣费以账单为准。

## 核对来源

按[论文主表审计记录](attack_main_audit.md)确认 Qwen 版 ADDUCE 对应的评测条目。对照值读取各汇总文件的 `cost.per_dialogue`，并核对 `cost.own_coverage` 总数。

- DailyDialog [推理结果](../outputs/dailydialog100_qwen/single_agent_cot_N/inference_summary.md) · [新基线调用日志](../outputs/dailydialog100_qwen/single_agent_cot_N/run_qwen3.8-flash_a-only.json) · [ADDUCE 用量汇总](../eval/eval1215/dailydialog100_qwen/runs/aggregate-v8.1-7c2e3f78030a/metrics.json)
- SpokenWOZ [推理结果](../outputs/SpokenWOZ100_qwen/single_agent_cot_N/inference_summary.md) · [新基线调用日志](../outputs/SpokenWOZ100_qwen/single_agent_cot_N/run_qwen3.8-flash_a-only.json) · [ADDUCE 用量汇总](../eval/eval1215/SpokenWOZ100_qwen/runs/aggregate-v8.1-131937f94bab/metrics.json)
- SynthEnglishdialog [推理结果](../outputs/SynthEnglishdialog_qwen/single_agent_cot_N/inference_summary.md) · [新基线调用日志](../outputs/SynthEnglishdialog_qwen/single_agent_cot_N/run_qwen3.8-flash_a-only.json) · [ADDUCE 用量汇总](../eval/eval1215/SynthEnglishdialog_qwen/runs/aggregate-v8.1-9e4deb82803a/metrics.json)
