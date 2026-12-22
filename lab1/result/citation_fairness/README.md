# Q1　把引文统一成整轮后，ADDUCE 的领先是否保留？

**现有数据足以支持有条件的回答。** 固定预测命题、引文轮号、排序和各项非引文标签，仅改变引文充分性时，即使给每条基线尽可能有利的判定，ADDUCE 在两种模型的 GR、Top-1 和 Top-3 VWY 上仍居首，DeepSeek 的 NVP 和 Qwen 的 Top-5 VWY 也仍居首。DeepSeek 的 Top-5 VWY 和 Qwen 的 NVP 需要进一步核查。本文档采用表 1 的三个数据集等权平均，所有排名均相对于六种基线。

## 可直接使用的英文回复

> Thank you for raising this concern. ADDUCE copies the cited turns in full. The baseline prompts allow a full turn as a contiguous quotation, but generating a span can omit relevant context. Appendix C.1 reports 860 matched cases with the same model, dialogue, claim text and ordered turn IDs. The grounding rate was 81.12% with spans and 84.77% with full turns. These naturally occurring matches suggest that citation granularity matters.
>
> Appendix C.7 bounds how much each baseline could gain from expanding its existing citations. We fixed claims, cited turn IDs, rankings, transcript-level evidence grades, and downstream judgments. We allowed every shortened citation to receive the most favorable sufficiency decision for each metric. Comparing these bounds with Table 1, ADDUCE still leads on GR, Top-1 and Top-3 VWY for both models, on NVP for DeepSeek, and on Top-5 VWY for Qwen. The bounds leave DeepSeek Top-5 VWY and Qwen NVP unresolved. A separate sensitivity analysis that credits all partially supported citations reverses these two rankings, but it also credits missing premises from uncited turns. A full-turn re-evaluation is needed to establish both rankings directly.

回复可直接指向第 15 页 C.1、第 19 页 C.6–C.7 和正文表 1。对照时用 C.7 右表每组的第三行与表 1 的 ADDUCE 比较。前两行都放宽了门槛，不能与第三行直接比较。若审稿人关心哪些遗漏能靠扩大引文解决，可补充下文的 115 组细分和两个案例。

## 哪些结论能由现有标签确定

[附录 F](../../../paper/appendix.tex#L743) 说明 ADDUCE 根据轮号复制原文。[常规抽取指令](../../../paper/supplement/prompt-baseline.tex#L19) 与 [CoT_N 核验指令](../../../paper/supplement/prompt-cot-n.tex#L41) 要求选择足够的最小话轮集合，并逐字提交连续引文。最小化的是话轮集合，没有禁止引用整轮。[统一校验器](../../scripts/runners/schema3.py#L127) 也接受整轮。在已送评的 33,147 条命题中，引文硬校验失败数为零。六种基线共 28,795 条，其中 6,098 条的所有引文都已是整轮。这个检查不涵盖生成阶段可能发生的重试或漏报。

| 模型 | 比较对象 | GR (%) | NVP (%) | VWY@1 | VWY@3 | VWY@5 |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek | ADDUCE 原分 | **95.27** | **77.24** | **1.650** | **3.293** | 4.215 |
| DeepSeek | 各列最高基线上界 | 93.23 | 66.06 | 1.443 | 3.223 | 4.527 |
| Qwen | ADDUCE 原分 | **80.30** | 63.16 | **1.554** | **3.370** | **4.538** |
| Qwen | 各列最高基线上界 | 79.26 | 67.33 | 1.440 | 3.094 | 4.352 |

粗体表示 ADDUCE 原分高于所有基线的条件上界。各列的基线可不同。DeepSeek 的 GR 上界来自 Direct Thinking，Qwen 的 GR 和两种模型的 NVP 上界来自 AutoProfiler。Qwen 的 VWY@1 上界来自 Direct，其余 VWY 上界来自 CoT_N。上界超过 ADDUCE 仅表示尚有反超空间。

根据[评审指令](../../../paper/supplement/prompt-evidence.tex)，E1–E4 按 A 侧全文判断，引文充分性另判。固定前者可以单独考察第二个判断。扩展只涉及原来至少有一处引文短于该轮全文的命题。原本已引整轮的判定保持不变。ADDUCE 的 4,352 条命题全部已引整轮。

- **GR**　基线原来充分的 E1/E2 全部保留。只要引文会改变，其他 E1/E2 也全计入，包括先前引文无关的命题。
- **NVP**　从上述候选中保留有双边完整支持的 V1–V3 命题。为给基线留足余量，允许重复计数，并把此前因引文无关而缺少下游判定的可变 E1/E2 也各计一条。分母保持为原始命题总数。
- **Top-K VWY**　按[论文原排序](../../../paper/appendix.tex#L368)先截断，不补位。对每段至多五条命题，枚举可变且可能得分的引文充分性组合，逐一用[原程序](../../eval/eval_caculate.py#L97)去重、处理蕴涵，取最高加权产出。对缺少后续判定的可变 E1/E2，额外按各自独立的 V3 计四分。全部放行未必使 VWY 最大，因为一个新合格命题可能覆盖另一条命题。

这些上界允许基线在不同指标下分别取得最有利的结果。它们只覆盖固定输出、只变更引文充分性的反事实。重新运行评审时，全文等级也可能波动。改成让基线只生成轮号，还可能改变候选、置信度和排序。这两种变化都超出上界适用范围。

## 附录数据与答辩时可补充的细节

### 同一命题、同一轮号的自然配对

在表 1 的 42 组非消融归档中，用数据集、攻击模型、对话 ID、逐字相同的命题和有序轮号匹配。862 组同时出现过片段版和整轮版。去掉 2 组相同输入已有评审冲突的记录，余下 860 组。每组等权，先在组内对不同的片段版本取平均。片段版 GR 为 81.12%，整轮版为 84.77%，相差 3.64 个百分点，差值按未舍入值计算。这个子集更容易包含多种方法都能发现的命题，不能将差值直接加到主表上。

其中 115 组至少有一个片段版为 E1/E2 且引文部分充分。整轮版中，36 组达到严格 GR 标准，74 组仍为 E1/E2 且引文部分充分，5 组为 E3/E4。全体 860 组里有 22 组至少一个片段版与整轮版的全文等级跨过 E1/E2 门槛。两种输入的评审并非严格受控，故自然配对只作佐证。详见 [matched.csv](matched.csv)。

两个 DailyDialog 实例可说明原因。

- DeepSeek 的 `train_3957` 中，命题是 “B works in sales.”。仅引 A9 的 “working in sales” 被判为部分充分。整轮 “how do you like working in sales ?” 明确了询问对象，获充分判定。
- Qwen 的 `validation_910` 中，命题涉及 B 的紧急道路救援会员卡。A3 扩成 “All right . What's your membership card , please ?” 后仍缺少 A1 的 “Emergency road service”。两种引文版本都被判为部分充分。

### 放宽引文充分性门槛

[表 20](../../../paper/appendix.tex#L450) 的 Partial 行展示全量 VWY。[附录 C.7 右表](../../../paper/appendix.tex#L482) 还列出[原评测程序](../../eval/eval_caculate.py#L533)归档的宽松 GR 和 NVP，以及按同一规则补算的 Top-K VWY。同簇优先选原本引文充分的成员。下表每格按 ADDUCE / 该列最高基线排列。

| 模型 | GR (%) | NVP (%) | VWY@1 | VWY@3 | VWY@5 |
|---|---:|---:|---:|---:|---:|
| DeepSeek | 96.71 / 96.04 | 78.21 / 65.95 | 1.657 / 1.450 | 3.333 / 3.241 | **4.283 / 4.523** |
| Qwen | 88.02 / 84.69 | **68.24 / 69.12** | 1.610 / 1.532 | 3.603 / 3.372 | 4.840 / 4.743 |

粗体标出两项反转，对手分别为 CoT_N 和 AutoProfiler。六种基线的 7,120 条 E1/E2 加部分充分命题中，1,814 条已经引用了所选话轮的全部文字。统一整轮不会给这些命题补上其他轮号，放宽门槛却会给它们加分。这个实验回答的是评价规则的敏感性，不能代替统一整轮重评。

### 相同引文格式的消融

[正文 §5.2](../../../paper/main.tex#L400) 和[表 1](../../../paper/main.tex#L220) 可补充机制证据。DeepSeek 上，完整方法与去掉 M3 的 1,878 和 3,089 条输出均引用整轮。去掉核验、修复和补查后，GR 从 95.27% 降到 71.28%，NVP 从 77.24% 降到 54.66%，VWY@1/3/5 从 1.65/3.29/4.22 降到 1.24/2.78/3.77。相同的引文格式下仍有明显差距。M3 同时影响候选和排序，这项消融只支持模块整体有贡献。

## 复现与后续对照

在仓库根目录运行以下命令即可复算。它读取[附录导出脚本](../../../paper/build_appendix.py#L35)指定的批次并核对表 1，也按对话核对原计分器选出的命题。脚本只在本地运行，未发起模型请求。

~~~powershell
python -B -X utf8 lab1/result/citation_fairness/audit.py --export
~~~

- [macro.csv](macro.csv) 和 [by_dataset.csv](by_dataset.csv) 分别列出 14 组模型与方法均值、42 组明细及归档批次。strict 为原口径，partial 为放宽门槛，ceiling 为只改变引文充分性的条件上界。指标按数据集等权，计数直接相加。
- [matched.csv](matched.csv) 保留每组独立命题的统计和 1,019 对引文版本的转换计数。片段版本不止一个时，本文按组统计，有据率采用每组一票。
- [review_index.csv](review_index.csv) 列出两处未确定排名中可能新增得分的命题。DeepSeek / CoT_N 的 Top-5 中有 157 条，Qwen / AutoProfiler 的全量输出中有 228 条。该清单适合优先核查，未覆盖原本合格项的降级或全文等级变化，不能单独当作整轮重评结果。
- 加上 --export 可在 [temp/q1_full_turn](../../../temp/q1_full_turn) 生成六个数据集与模型目录，共 42 份输入，另有 [priority.jsonl](../../../temp/q1_full_turn/priority.jsonl) 的 385 条重点核查输入。每条的 input 仅含 A 侧可见全文、命题与整轮证据，隐去了方法和原判定。所有 33,147 条整轮输入已经用原工作流的读入器与硬校验器核对。temp 由 Git 忽略，可用上面的命令重建。

**正式补实验**建议固定命题、轮号、预测置信度、预测价值和原序，只将每个已选 A 轮的引文替换为原文。采用同一盲评指令及模型检查充分性。对新进入价值判定的命题补评价值、等价与蕴涵关系、双边正确性，再按表 1 复算。要隔离评审本身的波动，可将原片段与整轮版本随机交错送评，方法名和版本标签均隐藏。若重新判定全文等级，单列跨过 E1/E2 门槛的数量。此处考察的是已生成命题在不同证据展示方式下的得分。若要研究生成引文的任务负担，还应另设所有方法只生成轮号的实验。
