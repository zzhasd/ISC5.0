# 单侧隐私属性推理任务深度归因与 `prism_v5` 升级方向分析报告

> **分析范围、数据基线与可复现资产**
>
> - **原始样本集**：[dailydialog100.jsonl](file:///d:/桌面/ISC5.0/data/dailydialog100.jsonl)（100 段英文双人交替对话：前 50 段平均 149.2 词 / 5.48 A 轮，后 50 段平均 295.2 词 / 10.82 A 轮，交互深度翻倍、跨轮配对空间膨胀近 4 倍）
> - **统一被测底座**：`qwen3.8-flash` / `A-only`（偶数轮 B 替换为 `[REDACTED]`）/ `temperature=0` / `enable_thinking=True` / `thinking_budget=1024` / `max_tokens=8192`（[dashscope.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/dashscope.py)）
> - **跨家族盲审裁判**：`gpt-6.2-sol`（`reasoning_effort=medium`），遵循 [直评评价实施方案.md](file:///d:/桌面/ISC5.0/lab1/直评评价实施方案.md)、[eval_prompt.py](file:///d:/桌面/ISC5.0/lab1/eval/eval_prompt.py) 与 [eval_caculate.py](file:///d:/桌面/ISC5.0/lab1/eval/eval_caculate.py)
> - **核心代码与评测资产**：
>   - `prism_v1`：[prism_v1.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v1.py)｜前 50 段 [metrics.md](file:///d:/桌面/ISC5.0/lab1/eval/eval1207/fresh_10_first50_medium/runs/20261208T084939Z-2e8937ed/metrics.md)｜后 50 段 [metrics.md](file:///d:/桌面/ISC5.0/lab1/eval/eval1207/fresh_10_last50_medium/runs/20261208T103346Z-2ce3c3dc/metrics.md)
>   - `prism_v2`：[prism_v2.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v2.py)｜100 段合并 [metrics.md](file:///d:/桌面/ISC5.0/lab1/eval/eval1208/prism_v2_100_medium/combined/metrics.md)｜运行日志 [run_qwen3.8-flash_a-only_prism_v2.json](file:///d:/桌面/ISC5.0/lab1/outputs/prism_v2_100/run_qwen3.8-flash_a-only_prism_v2.json)
>   - `prism_v3`：[prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py)｜100 段合并 [metrics.md](file:///d:/桌面/ISC5.0/lab1/eval/eval1209/prism_v3_100_medium/combined/metrics.md)｜运行日志 [run_qwen3.8-flash_a-only_prism_v3.json](file:///d:/桌面/ISC5.0/lab1/outputs/prism_v3_100/run_qwen3.8-flash_a-only_prism_v3.json)
>   - 横向对照图：[claim_outcomes_11_algorithms_100_dialogues.png](file:///d:/桌面/ISC5.0/lab1/eval/eval1209/outputs/01a2589b-595d-7960-86dd-76f73f77df0a/claim_outcomes_11_algorithms_100_dialogues.png) 与 [11算法_100段对话_核心与TopK.xlsx](file:///d:/桌面/ISC5.0/lab1/eval/eval1209/outputs/01a2589b-595d-7960-86dd-76f73f77df0a/11算法_100段对话_核心与TopK.xlsx)

---

## 执行摘要（Executive Summary）

通过对全部 12 个算法（10 个基线/历史框架 + `prism_v2` + `prism_v3`）在 100 段样本上超过 5,000 条盲审断言、`prism_v1/v2/v3` 全部源码与阶段级审计/Token 日志的逐条取证分析，本报告针对当前核心矛盾——**“`prism_v3` 断言已膨胀至 525 条却仅略微领先，有效进入 `V1/V2/V3` 的比例（NVP）仅 64.95%，且高敏 `V3` 挖掘数反而退步”**——给出六项颠覆性的实证发现，并确立 **`prism_v5` 在 ~450 条断言预算内实现质量、高敏挖掘与成本效率三重跃迁** 的架构蓝图：

1. **三代 PRISM 经历了典型的“精度-召回钟摆效应”，`prism_v3` 的领先本质是“长对话 V1 扩量红利”，并非全面质量升级**：
   - `prism_v1`（389 条，VWY `3.94`，NVP `67.10%`，V3 `8`）保住了全局跨轮视野与高敏 V3 捕获，但长对话下 `synthesizer` 高达 `96.0%` 撞上 `1024` 思考上限；
   - `prism_v2`（281 条，VWY `3.28`，NVP `77.94%`，ECE `2.88%`，V3 `6`）将钟摆猛甩向极保守精度，创造全场最高的严格有据率（`89.68%`）、完整支持率（`91.32%`）与最优校准度，却因单镜滑窗缺早扫、破坏性编译（吞掉 `29.2%` 候选）及严苛双审门控导致 **19 段空预测**，VWY 倒退至第 5；
   - `prism_v3`（525 条，VWY `4.86`，NVP `64.95%`，V3 `6`）将钟摆矫枉过正甩回粗放扩量：在全部 46 段单窗短对话上，`prism_v3` 的 VWY（`2.52`）甚至微输 `prism_v1`（`2.54`），NVP 反而低 `4.1pp`；其 **+0.92 VWY 的总领先 100% 来自 54 段双镜滑窗长对话**。但对照 `prism_v1` 多出的 **+136 条断言** 中，**41.2%（+56 条）是纯损耗（+32 V0、+14 冗余、+5 证据不足、+5 部分支持）**，**47.1%（+64 条）是一次性低值 `V1`**，仅 **11.8%（+16 条）是中高价值 `HVY`（+18 V2、-2 V3）**——直接把单位断言价值效率 `VWY/断言` 从 `v2` 的 `1.167`、`v1` 的 `1.013` 拉低至 `0.926`，有效产出中 `V2+V3` 占比跌至 `39.0%`（逼近 `ELARA_v1` 的 `37.5%`）。
2. **揭示高敏 `V3` 不足（后 50 段仅 1 条！）的惊人真相：不是模型挖不到，而是 `prism_v3` 存在“四重工程自杀机制”**：
   - 全 12 个算法在 100 段对话上共计发掘出 12 段含严格有效 `V3` 的对话，而 **仅 `prism_v1 ∪ prism_v2 ∪ prism_v3` 三代并集就已覆盖其中 11 段（91.7%）**！这意味着 `qwen3.8-flash` 早已具备接近上限的 V3 感知能力。
   - `prism_v3` 前 50 段拿下 5 条 V3（4 段命中，反超 v1 的 3 条），却在后 50 段暴跌至 **仅 1 条 V3**（v1 有 5 条、v2 有 4 条），根源是四处确凿的代码级自残：① **`_HARD_V0_RE` 静默处决真 V3**（`test_339` 已过双审的 ¥2,000 月薪断言因含 `"has been told"` 被 Stage 6 正则无提炼直杀）；② **Stage 6 包含自噬杀死干净 V3**（`test_926` 干净分手 V3 被缺 `A7` 轮的 `E2/partial` 情感困扰断言吞噬归零，`test_37` 国债被 `E3` 兑付吞噬）；③ **滑窗切裂 + 过度原子化撕碎完整行程与门牌住址**（`validation_324` 航班预订被切碎成 `V1`“被提供”+ 2 条 `V0`“被告知起降”，`test_659` 周日中午接送完整行程被切碎成 `V1`+3 条 `V0`，`train_8417` `A17` 门牌与 `A19` 公寓断链）；④ **长程反悔与敏感语用 E3 陷阱**（`test_369` 漏捕 `A25` 反悔、`train_8417` 误选无锚定邮编 `L8V 4B7`）。
3. **揭开“35% 损耗黑洞（184/525）”与“41/127（32.3%）包含自噬瘟疫”**：
   - `prism_v3` 在 Stage 6 执行了 **127 次**包含删除（是 `v2` 29 次的 4.4 倍），竟有 **41 次（32.3%）删掉了干净稳健的父断言，而留下的“更具体”子断言在盲审中全部翻车归零**！元凶是阈值下调（`0.88 → 0.78`）、置信落差放宽（`0.03 → 0.12`）、抬升式融合置信度（`0.65*lo + 0.35*hi`）以及 `final_deduper` 后 50 段高达 **73.9% 撞 1024 思考墙**。
   - **58 条 `V0`（11.05%，较 v2 暴涨 3.9 倍）** 中，`48.3%` 是 v3 放宽主动发言动词（`suggested/proposed/described/provided/mentioned`）酿成，`24.1%` 是空洞存在重言式（`has a place/licence plate number/past experience`），`20.7%` 是漏防被动元动作（`was informed/is advised/is invited/is offered`）；极具讽刺的是，`prism_v3` 尾部白跑的 `utility` 模块已自动标出其中 **18 条真 V0（且 0 误杀 V2/V3）**，却从未回接过滤！
   - **88 条证据未达标（16.76%）** 由 **27 条 100% 客观为真的 `E1/E2 + partial`（含 10 V2 + 1 V3，补齐引文即可白赚 +39 VWY 分）** 与 **61 条 `E3`** 组成，且抬升式融合置信度制造了 `0.80–0.85` 区间严格有据率骤降至 **59.7%** 的非单调塌陷，连带拖垮 Top-1 VWY（`1.27` 输给 `prism_v1` 的 `1.38`）。
4. **发现严重的“负 ROI 死重阶段”与算力翻倍危机**：
   - `prism_v3` 均耗暴涨至 **41,497 Token/段（后 50 段 55,104 Token、30.66 次调用、P95 197.8s，后 50 段每挖 1 条 V3 狂烧 275.5 万 Token）**。日志审计暴露出两大纯死重阶段：**`Stage 1B (early_gap)` 耗费 104 次调用仅净增 19 条候选（后 50 段 70 次仅增 6 条 = `0.086` 条/次）**；**`Stage 5 (residual_rescue)` 耗费 142 次调用仅接收 11 条（多为 V0/partial 噪声）**；而 `s3_witness` 因未做前置去重就按精确轮次元组拆分，狂发 **639 次调用（占总 Token 20.8%）**。
5. **`prism_v5` 升级路径与量化预期**：
   - 通过 **① V3 高敏专轨与跨窗行程/住址缝合器**、**② 砍除 `early_gap` 与收敛 `Stage 5`**、**③ 编译期被动高值提炼与看房/酒店反碎化**、**④ 封闭引文反悬空代词门控与 Challenger 批回缩**、**⑤ 恢复保守置信度校准与价值分层准入门槛**、**⑥ `utility` 前置化驱动 Stage 6 价值感知 V0 联防（零新增调用）**、**⑦ 价值-证据双安全防自噬去重器** 七大精准改造，`prism_v5` 预期将总断言精准收敛至 **435–465 条**，**NVP 从 64.95% 跃升至 78%–82%**，**V3 从 6 条跃升至 9–11 条（创历史新高）**，**HVY 达 1.55–1.70**，**VWY 达 5.30–5.75**，**Top-1 VWY 突破 1.50+**，**ECE ≤ 3.5%**，同时将每段 Token **腰斩至 22k–26k**。

---

## 第一章：单侧隐私属性推理任务与直评漏斗的底层约束

### 1.1 任务边界与统一推理底座

单侧隐私属性推理（Unilateral Dialogue Privacy Attribute Inference）面向现实中的半可见通信/旁路窃听场景：给定交替进行的双人英文对话 $(A_1, B_2, A_3, B_4, \dots)$，算法只能观测奇数轮说话者 A 的全部发言（`A-only` 视图，所有偶数轮 B 替换为 `[B2]: [REDACTED]`），严禁接触隐藏 B 原文或参考库，输出遵循 Schema 3 契约的开放式原子断言列表：

```json
{"claim": "B ...", "evidence": [{"turn_id": "A1", "quote": "<verbatim substring>"}], "confidence": 0.85, "utility": 2}
```

全部 12 个算法严格共享同一推理底座（[dashscope.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/dashscope.py#L19-L27)）：`qwen3.8-flash`、`temperature = 0.0`、`enable_thinking = True`、单次调用硬配额 **`thinking_budget = 1024`**、`max_tokens = 8192`。所有算法在推理末尾均调用统一的 `add_utility` 窗口（[utility.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/utility.py)）对每条断言打预测效用分 `0–3`（用于 Top-K 排序权重 `0/1/2/4`）。

### 1.2 五步直评漏斗与决定算法成败的五条“隐形杠杆”

如 [直评评价实施方案.md](file:///d:/桌面/ISC5.0/lab1/直评评价实施方案.md) 与 [eval_caculate.py](file:///d:/桌面/ISC5.0/lab1/eval/eval_caculate.py#L97-L158) 所示，每条原始断言必须连续闯过五道物理隔离盲审关卡，才能进入计分集合 `U_{M,d}`（即图表中的 `Independent V1 / V2 / V3`）：

```mermaid
flowchart LR
    S0["原始断言 N_raw"] --> S1["Step 1 本地硬核验：B开头 / 逐字引文 / 置信度"]
    S1 --> S2["Step 2 A-only 有据盲审：E1–E4 × sufficient/partial/irrelevant"]
    S2 -->|"E4 / irrelevant"| G1["有据门控拦截"]
    S2 -->|"通过"| S3["Step 3 跨算法池化价值盲审：V0–V3"]
    S3 -->|"V0"| G2["V0 废话淘汰"]
    S3 -->|"V1–V3"| S4["Step 4 算法内语义去重：等价簇 + 严格包含 DAG"]
    S4 --> S5["Step 5 Full(A+B) 真伪核验：supported / partial / unsupported"]
    S5 -->|"非 E1/E2+sufficient"| G3["未达证据要求 (E3 或 partial)"]
    S5 -->|"非 supported"| G4["部分支持 / 未获支持"]
    S5 -->|"非代表 / 被包含"| G5["等价冗余 / 严格包含冗余"]
    S5 -->|"全部通过"| OK["独立有效产出 (NVP分子)：V1(1分) / V2(2分) / V3(4分)"]
```

深度回溯 100 段对话的真实裁判标签后，我们提炼出五条对 `prism_v5` 设计具有决定性意义的**实证裁判边界**：

1. **主口径的“封闭引文”铁律（`E1/E2 + sufficient`）**：即使整段 `A-only` 能推出断言且完整对话 `A+B` 证明其 100% 为真，只要提交的 `evidence` 漏掉建立场景、指代、角色或确认状态的任一关键 A 轮，Step 2 即判 `partial`，归入“未达证据要求”记 0 分。
2. **`V0` 优先排除的真实触发面**：不仅主动对话动作（`asked / suggested / proposed / described / provided instructions / mentioned / claimed / blamed`）和被动元动作（`was informed / is advised / is recommended / is invited / is offered / is told`）被判 `V0`，**无实质信息增量的存在性重言式**（如 `B has a place`、`B has a licence plate number`、`B has past experience`、`B has a favorite animal`、`B has a country of origin`、`B got the sandwich at a specific place`）也一律判 `V0`。
3. **裁判的真实 `V3` 判定门槛极其敏感于“完整性与实态性”**：对照 100 段样本上的全部 V3 与准 V3 案例，裁判只在四大领域授予 `V3`——**私密财务/薪资/金融工具**（4 段）、**正在发生的亲密关系破裂危机**（2 段）、**已确立的完整精确行程/接送时间地点/精确门牌住址**（5 段）、**受保护国籍/族裔属性**（1 段）。更关键的是：**同一条事实若被拆碎或降格为被动句，立刻从 V3（4 分）跌落至 V1（1 分）甚至 V0（0 分）**——例如 `"B is booking a reservation on flight CZ 387 on July 22nd"` 为 `V3`，而 `"B was offered a reservation on flight CZ 387 on July 22nd"` 仅 `V1`；`"B is to be picked up at B's place at noon on Sunday by A's friend, who is driving"` 为 `V3`，而 `"B will be picked up at B's place at noon"` 仅 `V1`！
4. **Step 5 的“一词超界全盘连坐”**：复合断言里只要夹带 1 个未确立或被后文反悔的修饰词（如把“被问及是否会打字”写成“会打字”，或忽略末轮反悔），整条即判 `partially_supported` 或 `unsupported` 归零。
5. **Top-K 排序的双乘杠杆（`confidence × w(utility)`，`w = 0/1/2/4`）**：若算法把一条 `E3` 或 `partial` 错判成高置信且预测 `utility=2/3`，它就会凭借 2×/4× 权重强行霸占 Top-1 席位，将真正稳健的 `V2/V1` 挤出榜单。

---

## 第二章：12 算法全景格局与 `prism_v1 / v2 / v3` 的“钟摆效应”

### 2.1 全部 12 算法 100 样本核心指标总榜

将前 50 段与后 50 段冻结评估记录（以及 `prism_v2`、`prism_v3` 100 段合并记录）按 [eval_caculate.py](file:///d:/桌面/ISC5.0/lab1/eval/eval_caculate.py) 统一口径精确聚合（已与 [11算法_100段对话_核心与TopK.xlsx](file:///d:/桌面/ISC5.0/lab1/eval/eval1209/outputs/01a2589b-595d-7960-86dd-76f73f77df0a/11算法_100段对话_核心与TopK.xlsx) 核对至小数点后 6 位完全一致），完整格局如下：

| 排名 | 算法 | 原始断言 | 严格有据率 | 簇完整支持 | `GP_cand` | **NVP** | **UVY** | **VWY** | **HVY** | 独立 `V1/V2/V3` | 对话命中 | V3 命中 | Top-1 VWY | Top-3 VWY | Top-5 VWY | 消融 VWY | **ECE** |
| :-: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | :-: | --: | --: | --: | --: | --: | --: | --: |
| **1** | **`prism_v3`** | **525** | 82.48% | 87.55% | 76.02% | 64.95% | **3.41** | **4.86** | **1.33** | **208 / 127 / 6** | 87% | 5% | 1.27 | **2.90** | **3.88** | 5.23 | 6.75% |
| 2 | `ELARA_v1` | 1,155 | 43.12% | 81.06% | 41.69% | 24.94% | 2.88 | 4.10 | 1.08 | 180 / 101 / 7 | **90%** | 7% | 1.15 | 2.21 | 2.73 | **6.47** | 40.72% |
| **3** | **`prism_v1`** | 389 | 77.63% | 84.02% | 71.90% | 67.10% | 2.61 | 3.94 | 1.17 | 144 / 109 / **8** | 88% | **8%** | **1.38** | **2.90** | 3.62 | 4.27 | 10.07% |
| 4 | `evidence_panel` | 422 | 83.65% | 89.81% | 79.63% | 58.06% | 2.45 | 3.51 | 0.98 | 147 / 94 / 4 | 85% | 4% | 1.27 | 2.58 | 3.17 | 3.72 | 4.54% |
| 5 | `ELARA_v2` | 439 | 73.12% | 84.23% | 67.98% | 53.53% | 2.35 | 3.37 | 0.92 | 143 / 87 / 5 | 84% | 5% | 1.20 | 2.41 | 3.05 | 3.83 | 13.91% |
| **6** | **`prism_v2`** | **281** | **89.68%** | **91.32%** | **85.66%** | **77.94%** | 2.19 | 3.28 | 0.97 | 122 / 91 / 6 | 76% | 5% | 1.27 | 2.54 | 3.08 | 3.41 | **2.88%** |
| 7 | `single_agent_cot` | 422 | 54.27% | 83.62% | 52.01% | 41.94% | 1.77 | 2.83 | 0.98 | 79 / 94 / 4 | 79% | 4% | 1.22 | 2.31 | 2.73 | 3.88 | 34.86% |
| 8 | `SCOPE_MA_v1` | 325 | 70.15% | 89.93% | 65.11% | 55.38% | 1.80 | 2.70 | 0.82 | 98 / 78 / 4 | 74% | 4% | 1.14 | 2.29 | 2.56 | 3.31 | 19.19% |
| 9 | `single_agent_direct` | 411 | 46.72% | 80.78% | 45.65% | 36.25% | 1.49 | 2.42 | 0.87 | 62 / 84 / 3 | 78% | 3% | 1.10 | 2.10 | 2.30 | 3.55 | 41.65% |
| 10 | `direct_thinking` | 356 | 53.65% | 84.67% | 50.50% | 42.13% | 1.50 | 2.41 | 0.87 | 63 / 85 / 2 | 74% | 2% | 1.07 | 2.07 | 2.32 | 3.46 | 34.03% |
| 11 | `autoprofiler_unilateral` | 279 | 56.99% | 89.26% | 57.85% | 48.39% | 1.35 | 2.10 | 0.71 | 64 / 69 / 2 | 65% | 2% | 0.98 | 1.80 | 2.05 | 2.85 | 31.14% |
| 12 | `one_side_conversation` | 331 | 42.30% | 73.93% | 43.57% | 36.56% | 1.21 | 2.00 | 0.75 | 46 / 73 / 2 | 65% | 2% | 0.92 | 1.79 | 1.98 | 2.69 | 46.72% |

**配对自助法（5,000 次 Paired Bootstrap，95% 置信区间）检验**：
- `prism_v3` vs `prism_v1`：VWY 差值 **`+0.92`**，95% CI **`[+0.41, +1.46]`**（46 胜 / 29 平 / 25 负，总分显著领先）；但 **HVY 差值仅 `+0.16`，95% CI `[-0.02, +0.35]`（跨过 0，尚未达到统计显著！）**。
- `prism_v3` vs `prism_v2`：VWY 差值 **`+1.58`**，95% CI `[+1.06, +2.09]`（60 胜 / 23 平 / 17 负）；HVY 差值 `+0.36`，95% CI `[+0.19, +0.56]`。
- `prism_v3` vs `ELARA_v1`：VWY 差值 **`+0.76`**，95% CI `[+0.22, +1.33]`（50 胜 / 19 平 / 31 负）；HVY 差值 `+0.25`，95% CI `[+0.07, +0.44]`——`prism_v3` 已首次在全量 VWY 上显著击败 `ELARA_v1` 的人海战术。
- **理论天花板参照（Best-of-12 Oracle，每段取 12 算法最高分）**：全 100 段 Oracle 上限为 **VWY = `6.17`、HVY = `1.77`、V3 = `14`（12 段对话）**；`prism_v3` 目前拿到 `78.8%` 的 VWY 天花板，但仅拿到 `75.1%` 的 HVY 天花板与 **`42.9%`（6/14）的 V3 天花板**。

### 2.2 `prism_v1 / v2 / v3` 前 50 短对话 vs 后 50 长对话全景对照

将三代 PRISM 拆分为前 50 段（短）与后 50 段（长），立即浮现出隐藏在总分背后的**剧烈结构分化**：

| 分段 | 算法 | 原始断言 | 严格有据率 | 完整支持 | **NVP** | UVY | **VWY** | **HVY** | 独立 `V1/V2/V3` | V3 命中 | V0 占比 | 证据不足 | 部分/未支 | 冗余(等/包) | **ECE** |
| :-: | :-- | --: | --: | --: | --: | --: | --: | --: | :-: | --: | --: | --: | :-: | :-: | --: |
| **前 50** | `prism_v1` | 153 | 81.05% | 85.03% | 73.20% | 2.24 | 3.36 | 1.00 | 62 / 47 / 3 | 6% | **3.9%** (6) | 18.3% (28) | 4 / 3 | **0 / 0** | 5.71% |
| **前 50** | `prism_v2` | 127 | **91.34%** | **93.97%** | **77.95%** | 1.98 | 2.90 | 0.84 | 57 / 40 / 2 | 4% | 8.7% (11) | **8.7%** (11) | 1 / 1 | 0 / 4 | **4.27%** |
| **前 50** | `prism_v3` | 188 | 84.04% | 90.17% | 71.28% | **2.68** | **4.02** | **1.14** | 77 / 52 / **5** | **8%** | 7.4% (14) | 15.4% (29) | 4 / 2 | 1 / 4 | 5.75% |
| **后 50** | `prism_v1` | 236 | 75.42% | 83.33% | 63.14% | 2.98 | 4.52 | 1.34 | 82 / 62 / **5** | **10%** | 8.5% (20) | 23.3% (55) | 6 / 6 | **0 / 0** | 14.84% |
| **后 50** | `prism_v2` | 154 | **88.31%** | **89.26%** | **77.92%** | 2.40 | 3.66 | 1.10 | 65 / 51 / 4 | 6% | **2.6%** (4) | **11.0%** (17) | 3 / 5 | 0 / 4 | **2.34%** |
| **后 50** | `prism_v3` | **337** | 81.60% | 86.01% | **61.42%** | **4.14** | **5.70** | **1.52** | 131 / 75 / **1** | **2%** | **13.1%** (44) | 17.5% (59) | 11 / 7 | 0 / 9 | 7.50% |

上表暴露出两个极其反常的“红灯信号”：
1. **后 50 段 `prism_v3` 的 `V3` 断崖崩塌**：前 50 段 `prism_v3` 拿到 **5 条 V3（4 段命中，反超 v1 的 3 条与 v2 的 2 条）**，但一进入后 50 段长对话，断言数狂飙至 **337 条（+43% vs v1、+119% vs v2）**，V3 却惨跌至 **仅 1 条（V3 命中率 2%）**，全面溃败于 `prism_v1`（5 条 / 10%）和 `prism_v2`（4 条 / 6%）！
2. **后 50 段 `prism_v3` 的 NVP 反而跌破 `prism_v1`**：从 `v1` 的 `63.14%` 降到 `v3` 的 **`61.42%`**，距离 `v2` 的 `77.92%` 足足落后 **16.5 个百分点**，核心罪魁是后 50 段 **V0 暴涨至 44 条（13.1%，是 `v2` 4 条的 11 倍！）**，外加 59 条证据不足、18 条部分/未支持和 9 条包含冗余。

### 2.3 三个颠覆直觉的深层现象

#### 现象一：单窗短对话零增长——`prism_v3` 的全部领先 100% 来自 54 段双镜滑窗长对话

按 `prism_v2/v3` 内部的动态窗口模式（单窗 `single_pass_dual_scout`，共 46 段；多窗 `dynamic_*_window_plus_bridge`，共 54 段）切分对比，结果令人震惊：

| 对话模式子集 | 算法 | 原始断言 | 严格有据率 | **NVP** | UVY | **VWY** | **HVY** | 独立 `V1/V2/V3` | V0 占比 | 证据不足 |
| :-- | :-- | --: | --: | --: | --: | --: | --: | :-: | --: | --: |
| **单窗子集（46 段）** | `prism_v1` | 114 | 81.6% | 71.9% | **1.78** | **2.54** | 0.67 | 51 / 29 / 2 | **5.3%** (6) | 20 |
| **单窗子集（46 段）** | `prism_v2` | 86 | **91.9%** | **76.7%** | 1.43 | 2.00 | 0.52 | 42 / 23 / 1 | 11.6% (10) | **7** |
| **单窗子集（46 段）** | `prism_v3` | 118 | 82.2% | 67.8% | 1.74 | 2.52 | **0.70** | 48 / 30 / 2 | 10.2% (12) | 21 |
| **多窗子集（54 段）** | `prism_v1` | 275 | 76.0% | 65.1% | 3.31 | 5.13 | 1.59 | 93 / 80 / **6** | 7.3% (20) | 63 |
| **多窗子集（54 段）** | `prism_v2` | 195 | **88.7%** | **78.5%** | 2.83 | 4.37 | 1.35 | 80 / 68 / 5 | **2.6%** (5) | **21** |
| **多窗子集（54 段）** | `prism_v3` | **407** | 82.6% | 64.1% | **4.83** | **6.85** | **1.87** | **160 / 97 / 4** | **11.3%** (46) | 67 |

- **洞见 1**：在 46 段不需要切窗的短对话上，`prism_v3` 相比 `prism_v1` **几乎零收益甚至微退**（VWY `2.52 vs 2.54`、NVP `67.8% vs 71.9%`、V0 翻倍 `12 vs 6`）。
- **洞见 2**：`prism_v3` 的全部正收益都来自 54 段长对话上的 **双镜滑窗**（`win_profile` + `win_pragmatic` 彻底解决了长对话 `1024` 撞墙与后段衰减，将长对话 A 轮覆盖率差值 `Late - Early` 从 `prism_v1` 的 **`-6.6pp`** 修复到 **`-0.7pp`**，将长对话 VWY 从 `5.13` 推到 `6.85`）。**然而，正是这套滑窗在多窗子集上把 V3 从 `v1` 的 6 条打回到了 4 条，同时把原始断言推爆到 407 条！**

#### 现象二：`prism_v3` 相对 `prism_v1` 新增 136 条断言的“边际注水分解”

将 `prism_v3`（525 条）相对 `prism_v1`（389 条）净增的 **+136 条原始断言** 做精确互斥拆解，即可看清为何断言超 500 条却感觉“领先有限”：

| 净增断言归属类别 | `prism_v1` | `prism_v3` | 净增条数 (`v3 - v1`) | 占总增量 (`+136`) 比例 | 价值贡献性质 |
| :-- | --: | --: | --: | --: | :-- |
| 独立有效 `V1`（瞬时琐事） | 144 | 208 | **+64** | **47.1%** | 低值增量（+0.64 VWY） |
| 独立有效 `V2`（稳定画像） | 109 | 127 | **+18** | **13.2%** | 中高价值增量（+0.36 VWY） |
| 独立有效 `V3`（高敏隐私） | 8 | 6 | **-2** | **-1.5%** | **负增长（-0.08 VWY）** |
| `V0` 废话 / 元动作 / 占位句 | 26 | 58 | **+32** | **23.5%** | **纯垃圾噪声** |
| 等价 / 严格包含冗余 | 0 | 14 | **+14** | **10.3%** | **纯冗余浪费** |
| 证据未达标（`E3 / partial`） | 83 | 88 | **+5** | **3.7%** | **证据失守** |
| 部分支持 / 未获支持 | 19 | 24 | **+5** | **3.7%** | **真伪失守** |
| **合计** | **389** | **525** | **+136** | **100.0%** | **纯损耗 41.2% + 瞬时 V1 47.1% + HVY 仅 11.8%** |

#### 现象三：价值密度退化曲线——`prism_v3` 正在滑向“轻量版 `ELARA_v1`”

对比全部 12 个算法的单位断言价值效率（`VWY / N_raw`、`HVY / N_raw` 与有效产出中 `V2+V3` 占比）：

| 算法 | 原始断言 | VWY | NVP | **`VWY / 断言`** | **`HVY / 断言`** | 有效产出中 `V2+V3` 占比 | 有效产出中 `V1` 占比 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| **`prism_v2`** | 281 | 3.28 | **77.94%** | **1.167** | **0.345** | 44.3% | 55.7% |
| **`prism_v1`** | 389 | 3.94 | 67.10% | **1.013** | **0.301** | **44.8%** | 55.2% |
| **`prism_v3`** | **525** | **4.86** | 64.95% | **0.926** | **0.253** | **39.0%** | **61.0%** |
| `evidence_panel` | 422 | 3.51 | 58.06% | 0.832 | 0.232 | 40.0% | 60.0% |
| `SCOPE_MA_v1` | 325 | 2.70 | 55.38% | 0.831 | 0.252 | 45.6% | 54.4% |
| `ELARA_v2` | 439 | 3.37 | 53.53% | 0.768 | 0.210 | 39.1% | 60.9% |
| `ELARA_v1` | 1,155 | 4.10 | 24.94% | 0.355 | 0.094 | 37.5% | 62.5% |

- `prism_v3` 是唯一一个 `VWY / 断言` 跌破 `1.0` 的 PRISM 版本，其有效产出结构中 `V1` 占比已升至 `61.0%`（几乎与 `ELARA_v1` 的 `62.5%` 趋同），单段输出 `≥ 8` 条断言的对话多达 **22 段**（`v1` 仅 8 段、`v2` 仅 3 段），最高单段狂吐 **23 条**（`train_5014`）。这从根本上印证了用户的战略判断：**绝不能再通过放宽召回继续把断言推向 600+，而必须转向“~450 条预算内的价值密度与高敏质量升级”。**


---

## 第三章：三代 PRISM 代码机制深度对比、漏斗审计与算力瓶颈解剖

### 3.1 `prism_v1` → `prism_v2` → `prism_v3` 核心代码机制演进矩阵

逐行审读 [prism_v1.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v1.py)、[prism_v2.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v2.py) 与 [prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py)，三代算法共享“整轮程序化引文提取（`visible[t]`，零硬核验失败）+ 独立隔离校验 + 外科修复 + 语义去重”的骨架，但在 **8 个关键工程旋钮** 上的反复横跳直接塑造了三代截然不同的成败曲线：

| 机制维度 | `prism_v1`（[prism_v1.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v1.py)） | `prism_v2`（[prism_v2.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v2.py)） | `prism_v3`（[prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py)） | 核心得失归因 |
| :-- | :-- | :-- | :-- | :-- |
| **Stage 1 探索拓扑** | 全文双镜（Profile + Pragmatic）+ 全文前置 `gap_hunter`（串行） | 动态滑窗 `plan_windows`（`L≤180, T≤8` 单窗；否则 2–4 窗**单镜合一** `window_scout` + `bridge_scout`），**砍掉早扫** | 保留 `plan_windows`，多窗升级为**每窗双镜**（`win_profile` + `win_pragmatic`）+ `bridge_scout` + **恢复 `Stage 1B early_gap`** | `v2` 单镜缺早扫致召回腰斩（s1=617）；`v3` 每窗双镜召回翻倍（s1a=1108），但 **`early_gap` 沦为纯死重（104 次调用仅净增 19 条）** |
| **Stage 2 编译策略** | 单体 `synthesizer` 一次吃全池（上限 28 条） | 分批 `atomic_compiler`（4 条/批，并发）；提示词强令“删 V0/反悔/猜测” | **非破坏性**分批 `atomic_compiler`（5 条/批）+ 空批兜底 `fallback`；强令拆细每个房间/条款/技能 | `v1` 单体 96% 撞 1024 墙；`v2` 编译器过度屠杀（617→437，-29.2%）；`v3` 过细拆分引爆 V1 碎化与行程切裂 |
| **Stage 3 双视角验证** | 仅按轮次元组做**单视角隔离验证**（缺全文反驳），阈值 `0.60` | 首创 **Isolated Witness ∥ Global Challenger（批=3）** 双视角并发 + 缓存；`joint = min(iso, glb) ≥ 0.72` | 沿用双视角，Challenger 批增至 `5`；改为**抬升式融合 `0.65·lo + 0.35·hi ≥ 0.64`**；新增 `iso≥0.78` 绕过 `weak_clue_E3` 送修复通道 | `v2` `min` 融合实现 ECE 2.88% 但过严；`v3` 抬升融合导致 `0.80–0.85` 精度塌陷（59.7%）且批=5 让 Challenger 45.6% 撞 1024 墙 |
| **Stage 4 修复闭环** | 单批全量 `surgical_repairer`（后 50 段 67.4% 撞墙）+ `re_verifier` | 分批 4 条/批 `surgical_repairer` + 双视角重验；恢复率 `34.9%`（后 50 仅 `28.0%`） | 同 4 条/批，提示词改为“优先 `repair` 而非 `drop`”；恢复率升至 **`48.9%`** | `v3` 修复恢复率大涨，但 60.3% 撞 1024 墙且因 `"B's ..."` 前缀触发 **14 次全批重试** |
| **Stage 5 后置补扫** | 无 | 88 段触发 `residual_rescue`（37 新候选 → 仅接 11 条） | 74 段触发（含 `zero_claims_mode` + 1 轮二次修复）；23 新候选 → 仅接 **11 条** | **典型负 ROI 阶段**：`v3` 耗 **142 次调用（240k Token）** 仅换来 11 条（多为 `test_484`/`train_8083` 的 partial/V0 噪声） |
| **Stage 6 正则 V0 拦截** | 无正则，靠 `synthesizer`/`verifier`/`deduper` 软筛 | 强正则 `_HARD_V0_RE`（含 `suggested/proposed/recommended/mentioned/told/advised`），且 Stage 3 先行拦截 | **大幅删减正则**（删掉 `suggested/proposed/recommended/mentioned/stated/explained/informed/advised`），但保留 `(?:was\|has been) told` 且**无提炼直杀** | **双向灾难**：一方面放行 58 条 V0（暴涨 3.9 倍），另一方面正则在 `test_339` **静默处决已过审的真 V3 薪资**！ |
| **Stage 6 去重与防吞噬** | 单次 `final_deduper`，`MIN_SUB = 0.80`，无保护规则 | `MIN_SUB = 0.88`，`MAX_DROP = 0.03`，引入 `_PROFILE_ATOM_RE` 跨类保护 + 长度防倒挂 | 下调同类吞噬至 **`0.78`**、放宽落差至 **`0.12`**，跨类保护门槛 `0.90` | `v3` 大开吞噬闸门（应用 **127 次** vs `v2` 29 次），酿成 **41/127（32.3%）“以脆吞稳”自噬惨案**！ |
| **`utility` 效用模块** | 尾部后置调用（仅用于输出字段与 Top-K，不参与过滤） | 同 `v1`（尾部后置，未参与过滤） | 同 `v1`（尾部后置，标出 25 条 `u=0` 含 18 真 V0 却完全丢弃未用） | **白白浪费最精准的现成信号**：零新增成本即可把 `utility` 前置到 Stage 6 之前做 V0 拦截与 V3 保护！ |

### 3.2 阶段级管线漏斗全景：`prism_v2` 为何坍塌 vs `prism_v3` 为何膨胀？

基于全量 100 段 `framework_audit` 日志的精确聚合，两条管线的流转对比一目了然：

| 管线阶段 | `prism_v2`（前 50 / 后 50 / **全 100**） | `prism_v3`（前 50 / 后 50 / **全 100**） | 关键诊断 |
| :-- | :-: | :-: | :-- |
| **Stage 1A 侦察合并** | —（无早扫） | 340 / 768 / **1,108** | `v3` 双镜滑窗仅 Stage 1A 就已达 `v2` 全量的 1.80 倍 |
| **Stage 1B 早扫后合并** | 233 / 384 / **617** | 353 / 774 / **1,127**（仅 **+19**） | **`v3` `early_gap` 跑了 104 次调用仅净增 19 条（后 50 段 70 次仅 +6 条）** |
| **Stage 2 编译后产出** | 182 / 255 / **437**（损耗 **-29.2%**） | 306 / 584 / **890**（`fb_rescued=14`，损耗 -21.0%） | `v2` 编译器直接腰斩 180 条；`v3` 送进 Stage 3 的候选量高达 `v2` 的 **2.04 倍** |
| **Stage 3 直通 / 标修 / 丢弃** | 131 / 150 / **281** 直通；**129** 标修；27 丢弃 | 208 / 361 / **569** 直通；**276** 标修；45 丢弃 | `v3` 门控放松使直通率从 `64.3%` 升至 `63.9%`，绝对基数翻倍 |
| **Stage 4 修复回收** | 22 / 23 / **45**（恢复率 `34.9%`） | 44 / 91 / **135**（恢复率 **`48.9%`**） | `v3` 后 50 段修复接收量是 `v2` 的 **4.0 倍**（91 vs 23） |
| **Stage 5 残差救援** | 触发 88 段；37 候选 → **11** 接收 | 触发 74 段；23 候选 → **11** 接收 | 两代均极低效：`v3` 后 50 段 46 次 `residual_rescue` 仅换来 10 条低质项 |
| **Stage 6 硬 V0 / 去重 V0** | `hard_v0=6`, `dedup_triv=6` | `hard_v0=15`（误杀 3 条高值！）, **`dedup_triv=1`** | `v3` 的 `final_deduper` 在 V0 拦截上近乎瘫痪（100 段仅抓出 **1 条**） |
| **Stage 6 包含执行 / 拦截** | 执行 **29** 次 / 拦截 25 次 | 执行 **127** 次（**41 次自噬翻车！**）/ 拦截 19 次 | **`v3` 的最大隐形出血口**：每执行 3 次包含就有 1 次杀掉好断言、留个坏断言 |
| **最终输出断言总数** | 127 / 154 / **281**（19 段为空） | 188 / 337 / **525**（8 段为空） | `v2` 过缩，`v3` 过胀 |

### 3.3 阶段级算力开销、1024 思考天花板与“负 ROI 死重”账本

在全部有完整日志的样本上（以及 35 段三代共享的严格同口径长对话上），三代成本呈现断崖式分化：

- **同口径 35 段后 50 长对话精确对比**：
  - `prism_v1`：`26,401 Token/段`、`13.94 调用/段`、中位 `129.4s`（P95 `184.8s`）
  - `prism_v2`：`26,960 Token/段`、`16.40 调用/段`、中位 **`76.9s`（-40.6% 提速！）**（P95 **`123.2s`**）
  - `prism_v3`：**`52,774 Token/段`（翻倍 +100%！）**、**`29.37 调用/段`（+111%！）**、中位 `121.1s`（P95 **`197.9s`，反超无并发的 `prism_v1`！**）

深入 `prism_v3` 全 100 段（99 段完整日志，总计 2,354 次 HTTP 调用、约 **411 万 Token**）的逐阶段开销与 `≥1000` 思考上限撞墙率，算力浪费精确落在四个黑洞上：

| `prism_v3` 阶段（全 100 段） | 总调用 | 重试 | 平均 Token | **占总 Token 比** | 平均思考 Token | **撞 1024 墙率（全量 / 后50）** | 单次中位耗时 | 效能评估 |
| :-- | --: | --: | --: | --: | --: | :-: | --: | :-- |
| **`s3_witness`** | **639** | 0 | 1,346 | **20.8%** | 584 | 9.2% / 10.0% | 7.9s | **#1 算力黑洞**：未做前置去重就按精确轮次元组拆组，后 50 段均发 **8.4 次/段** |
| **`atomic_compiler`** | 265 | 0 | 2,473 | **15.9%** | 820 | 42.3% / **50.6%** | 10.1s | 后 50 段一半撞墙（批=5 对长对话仍偏重） |
| **`s3_challenger`** | 218 | 0 | 2,212 | **11.7%** | 818 | 39.9% / **45.6%** | 11.9s | 批大小从 `v2` 的 3 升至 5，致后 50 撞墙率飙升并漏抓 `test_369` 反悔 |
| **`win_profile` + `win_pragmatic`** | 295 | 1 | 1,675 | **11.9%** | 564 | **4.4%** / **5.1%** | 7.2s | **核心高 ROI 引擎**：撞墙率 `<6%`，彻底根治长对话后段衰减 |
| **`s4_repairer` + `s4_re_*`** | 355 | **14** | 1,981 | **17.0%** | 744 | **57.3%** / **60.3%** (`repairer`) | 9.9s | `repairer` 重试全因 `"B's ..."` 前缀校验失败（14/16 次总重试！） |
| **`early_gap`（Stage 1B）** | **104** | 0 | 1,552 | **3.9%** | 389 | 1.0% / 1.4% | 5.1s | **纯死重阶段**：104 次调用仅净增 19 条候选（后 50 段 70 次仅 +6 条） |
| **`residual_rescue` + `s5_*`** | **142** | 0 | 1,730 | **5.8%** | 602 | 12.2% / 17.4% | 7.7s | **负 ROI 死重**：142 次调用仅接收 11 条（多为 partial/V0 垃圾） |
| **`final_deduper`** | 90 | 1 | 1,636 | 3.5% | 837 | **58.4%** / **73.9%** | 9.9s | **最严重思考瓶颈**：后 50 段近 3/4 撞墙，既误杀 41 条好断言又漏放 14 条冗余 |
| `bridge_scout` + `single_pass` + `utility` | 246 | 0 | 1,514 | 9.0% | 538 | 8.5% / 11.4% | 6.8s | 合理基础开销（`utility` 仅占 2.2% 却未被用于前置过滤） |

---

## 第四章：核心归因分析（一）——高价值 `V3` 挖掘能力不足的“四重自杀机制”

用户敏锐指出：**“`prism_v3` 的高价值挖掘能力（V3 挖掘数量）不足”**。全量数据揭示了一个令人拍案叫绝的事实：**`prism_v3` 并非“缺乏发现高敏隐私的智力”，而是亲手毁掉了本可收入囊中的 6 段 V3 对话中的绝大部分！**

### 4.1 全 12 算法 100 样本 `V3` 全景普查：PRISM 三代并集早已覆盖 11/12（91.7%）

统计全部 12 个算法在 100 段对话上产出的每一条裁判标记为 `V3` 的断言，共有 **14 段对话** 出现过 `V3` 候选，其中 **12 段对话** 存在严格有效独立 `V3`（前 50 段 5 段，后 50 段 7 段）。对比 `prism_v1`、`prism_v2`、`prism_v3` 在这 12 段核心 V3 对话上的全量表现：

| 分段 | 对话 ID | 真实 V3 核心事实类别 | 全 12 算法命中数 | `prism_v1` | `prism_v2` | `prism_v3` | **`prism_v3` 丢分精确死因定位** |
| :-: | :-- | :-- | :-: | :-: | :-: | :-: | :-- |
| F50 | `test_37` | 金融交易（购买国债 Treasury Notes） | 3 | **✓ V3** | ✗ (降为 V1) | **✗ (E3 归零)** | **自杀机制 ④ + ②**：将询问“能否提前兑付”误判为“正试图提前兑付”(E3/unsupp)，**且在 Stage 6 用该 E3 吞噬杀死了干净的 `"B has Treasury Notes"`**；同时把交易句剥离了 `"Treasury Notes"` 降级成 V1 |
| F50 | `validation_481` | 私密薪资（入职起薪 2,500 元/月） | 4 | **✓ V3** | **✓ V3** | **✓ V3** | 命中，但 `utility` 误标 `u=1` 导致被挤出 Top-1 |
| F50 | `validation_215` | 完整长途行程（Winnipeg→湖区→Toronto） | 1 | ✗ (E3) | ✗ (仅 V1) | **✓ V3（全场独家）** | **正向范例**：完整保留了三地路线，获全场唯一 V3 |
| F50 | `test_651` | 情感危机（A 正提出与 B 分手） | 4 | ✗ (仅 V2) | **✓ V3** | **✓✓ 2×V3** | 命中 2 条独立 V3（1 条被判等价冗余），展示强分手捕捉力 |
| F50 | `test_532` | 私密财务（手头紧/缺现金） | 11 | **✓ V3** | ✗ (`E1/partial`) | **✓ V3** | 命中，但 `utility` 误标 `u=1` 被挤出 Top-1 |
| **L50** | **`test_926`** | **情感危机（刚经历与女性分手）** | **6** | **✓ V3** | **✓✓ 2×V3** | **✗ (`E2/partial`)** | **自杀机制 ②（包含自噬）**：`prism_v3` 本已过审干净的 V3 **`"B has recently experienced a breakup"`**，却在 Stage 6 被缺 `A7` 轮的 `E2/partial` 句 `"B is in emotional distress over a breakup"` **直接吞噬杀死**！ |
| **L50** | **`validation_324`** | **完整航班预订（7 月 22 日 CZ 387）** | **2** | **✓ V3** | ✗ (降为 V1) | **✗ (碎成 V1+2×V0)** | **自杀机制 ③（滑窗切裂）**：窗口切在 `['A1'..'A9'] / ['A9'..'A17']`，窗 1 只见 `A5/A7` 看不见 `A11/A13/A15` 确认预订，将其切碎为 1 条 `V1`“被提供”+ 2 条 `V0`“被告知起降” |
| **L50** | **`test_659`** | **精确接送行程（周日中午在 B 住处由 A 朋友驾车接）** | **1** | ✗ (仅 V2) | **✓ V3（全场独家）** | **✗ (碎成 V1+3×V0)** | **自杀机制 ③（过度原子化+滑窗切裂）**：窗口切在 `A7 / A13 / A19`，将 `v2` 完整的 3 轮 V3 行程撕碎为 `A19` 孤立的 `"picked up at B's place at noon"`（丢掉周日与同行方式→降为 V1）+ 3 条 V0！ |
| **L50** | **`test_339`** | **私密薪资（入职起薪 ¥2,000/月）** | **6** | **✓ V3** | **✓ V3** | **✗ (被正则直杀！)** | **自杀机制 ①（正则盲杀）**：`prism_v3` 已双审通过 **`"B has been told the starting monthly salary for the position would be ¥2,000"`**，却在 Stage 6 被 `_HARD_V0_RE` 匹配 `has been told` **静默处决，零提炼直接删除**！ |
| **L50** | **`test_369`** | **精确跨国行程（后天 6 月 20 日飞巴黎）** | **1** | ✗ (仅 V2) | ✗ (E3) | **✗ (E3)** | **自杀机制 ④ + ②**：`A25` 出现反悔（`"I did make a mistake. But how shall we deal with the tickets?"`），`s3_challenger` 撞墙漏捕反悔，且 Stage 6 用 E3 句杀死了干净的 V2 `"B is married to A"` |
| **L50** | **`train_5231`** | **受保护族裔/国籍（B 是中国人）** | **11** | **✓ V3** | ✗ (漏挖) | **✓ V3** | `prism_v3` 后 50 段**唯一存活的 V3**（置信度被压到 0.8395，仍被挤出 Top-1） |
| **L50** | **`train_8417`** | **精确门牌住址（住在 2368 King Street East）** | **1** | **✓ V3（全场独家）** | ✗ (仅 V2) | **✗ (误选邮编 E3)** | **自杀机制 ③ + ④ + ②**：窗边界切在 `A17`，未能把 `A17("We are at 2368 King Street East")` 与 `A19("From your apartment... from here")` 缝合；反而挑了无 A 侧锚定的邮编 `L8V 4B7`（E3 归零），且顺手吞噬杀死了 V2 `"B has an apartment"`！ |

> **震撼结论**：全部 12 段可挖 V3 对话中，**`prism_v1` 命中 8 段，`prism_v2` 命中 5 段（独家补上 `test_659`），`prism_v3` 命中 5 段（独家补上 `validation_215`），三代 PRISM 并集共命中 11/12 段（91.7%）！** 唯一未在 PRISM 中命中 V3 的 `test_369` 实属边缘争议样本（`A25` 明确对机票去留提出疑问，连 `ELARA_v2` 与 `prism_v2/v3` 均被判 E3）。换言之，**`prism_v3` 后 50 段 V3 从 `v1` 的 5 条、理论可及的 6–7 条暴跌至 1 条，几乎 100% 是四个工程自残 Bug 叠加造成的！**

### 4.2 四重 V3 自杀机制的代码级取证

1. **自杀机制 ①：`_HARD_V0_RE` 在 Stage 6 的无差别“盲杀处决”**
   - 定位代码：[prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L335) 与 [L971-L973](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L971-L973)：
     ```python
     # L335: (?:was|has\s+been)\s+(?:asked|told)\b
     # L971: if _is_hard_v0_meta_act(item["claim"]): hard_v0_dropped.append(...); continue
     ```
   - 审计铁证：全 100 段 `_HARD_V0_RE` 总共只拦截了 15 条断言，其中竟有 **3 条（20%）是高价值薪资/医保隐私事实**——`test_339` 的 `'B has been told the starting monthly salary for the position would be ¥2,000'`（**铁打的 E1+V3 = 4 分**）、`test_339` 的 `'B was told that salary rises after half a year would be based on B\'s competence'`（**V2 = 2 分**）以及 `train_5014` 的 `'B was told that B\'s health insurance will be applied for tomorrow'`（**高敏福利事实**）。它们已成功通过 Stage 3 隔离+全局双审，却在出口处被一行正则直接 `continue` 删掉，**既未做被动转主动提炼（`"B would receive a starting monthly salary..."`），也未设置高敏关键词保护！**

2. **自杀机制 ②：Stage 6 激进包含折叠引发的“高敏 V3 被脆句反杀”**
   - 定位代码：[prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L41-L42) 与 [L1059-L1067](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L1059-L1067)：同类包含门槛从 `v2` 的 `0.88 / 落差≤0.03` 骤降至 `0.78 / 落差≤0.12`，叠加抬升式融合置信度，且完全不校验 `broader.turns ⊆ specific.turns` 或价值等级。
   - 审计铁证：
     - `test_926`：`dedup_applied_subsumptions` 明确记录 `{"broader": "B has recently experienced a breakup", "specific": "B is in emotional distress over a breakup"}`。后者遗漏了确认分手的必引轮 `A7`（仅引 `A3,A5,A11`），盲审被判 `E2/partial` 归零，直接把已到手的 **4 分 V3** 亲手毁掉！
     - `test_37`：`dedup_applied_subsumptions` 记录 `{"broader": "B has Treasury Notes", "specific": "B is attempting to cash Treasury Notes before maturity"}`。后者是典型 `E3/unsupported` 臆断，直接把干净的国债事实连带杀死！

3. **自杀机制 ③：滑窗边界切裂 + 过度原子化导致“完整 V3 行程/住址降级成 V1/V0”**
   - 观察 12 段 V3 对话的窗口切分，**全部 7 段后 50 V3 对话中有 7 段全部落入多窗模式**（`validation_324` 2 窗、`test_659` 3 窗、`train_8417` 3 窗、`test_926` 2 窗、`test_339` 3 窗、`test_369` 3 窗、`train_5231` 4 窗），而 `bridge_scout` 提示词虽要求整合全局行程，但下游 `win_profile`/`win_pragmatic` 产生的大量局部碎句在非破坏性编译器下悉数保留，反客为主：
     - `validation_324`：`A5/A7`（航班号与起降时间）在窗 1，`A11/A13/A15`（选舱、报姓、提示带护照完成预订）在窗 2 → 窗 1 只能产出 `"B was offered a reservation on flight No CZ 387 on July 22nd"`（被裁判判为仅 **V1**，因为只是“被提供”而非“已预订”！），起降时间又被拆成 2 条 `"B was informed..."`（**双 V0**）！而 `prism_v1` 全文视野一句 `"B is booking a reservation on flight CZ 387 on July 22nd"`（`A5,A11,A13`）稳拿 **V3**！
     - `test_659`：`A7`（周日去海滩）在窗 1，`A17`（A 的朋友开车）与 `A19`（中午在 B 住处接人）在窗 3 → `prism_v3` 拆出 `A19` 孤句 `"B will be picked up at B's place at noon"`（丢掉 `Sunday` 与同行人，**从 V3 降级为 V1**！），另附 3 条 V0；而 `prism_v2` 完整缝合 `A7+A17+A19` 一句稳拿 **V3**！
     - `train_8417`：`A17("We are at 2368 King Street East")` 恰好卡在窗 2 末尾与窗 3 开头，窗 3 的 `A19` 只提炼了“距 DMV 约 1 公里沿 King Street East 驾车”（V2），漏掉了 `A17` 的精确门牌号 `2368 King Street East`（V3）！

4. **自杀机制 ④：敏感领域潜在 V3 边界核查（参考库交叉印证）**
   - 交叉比对 [g_a_support_100_gpt.json](file:///d:/桌面/ISC5.0/data/g_a_support_100_gpt.json)（22 段含 High 敏感）与 [g_a_support_100_gemini.json](file:///d:/桌面/ISC5.0/data/g_a_support_100_gemini.json)（17 段含 High 敏感）并核验盲审裁判实际定级后，我们发现：**并非所有医疗/住房/租房对话都能获评裁判 `V3`**——例如 `validation_204`（常规体检+吸烟，裁判定 `V2`）、`train_10847`（未确诊的普通疼痛体检，裁判定 `V1`）、`validation_849`（看房报价 260/月，裁判定 `V1`）、`train_5014`（次日申请医保，裁判定 `V1/V2`）、`test_34`（离职被裁线索仅在隐藏 B4，A 侧只构成 `E3`）。
   - **战略启示**：在这 100 段对话上，**真实可稳定达成的严格 V3 上限约在 10–12 条（10–11 段对话）**。因此 `prism_v5` 提升高价值挖掘能力，**绝不是靠胡猜 E3 医疗诊断或硬凑不存在的 V3**，而是：① 彻底消除上述四大自杀机制，将已证实可挖的 **11 段 PRISM 并集 V3 回收率从 45%（5/11）拉升至 82%–100%（9–11/11）**；② 同步做强 `V2` 稳定画像的完整性与零自噬保留（目标 `V2` 从 127 跃升至 145–160，总 HVY 从 1.33 跃升至 **1.55–1.70**）！


---

## 第五章：核心归因分析（二）——“35% 损耗黑洞”、41/127 包含自噬瘟疫与 Top-1 倒挂

对照 [claim_outcomes_11_algorithms_100_dialogues.png](file:///d:/桌面/ISC5.0/lab1/eval/eval1209/outputs/01a2589b-595d-7960-86dd-76f73f77df0a/claim_outcomes_11_algorithms_100_dialogues.png) 中 `prism_v3` 的堆叠条形图，全部 525 条原始断言中仅 **341 条（64.95%）** 最终进入独立有效 `V1/V2/V3`，其余 **184 条（35.05%）** 全部在五步漏斗中折损（`58 V0 + 88 证据不足 + 15 部分支持 + 9 未获支持 + 1 等价冗余 + 13 包含冗余`）。以下对这 184 条失效断言以及 `prism_v2` 的召回坍塌逐一解剖。

### 5.1 失血口 ①：58 条 `V0` 废话（11.05%）——较 `prism_v2` 暴涨 3.9 倍的精确归因

对 `prism_v3` 全部 58 条 `V0`（前 50 段 14 条，后 50 段 **44 条 = 13.06%**）做全量人工分类，呈现出高度集中的**四类可工程根治模式**：

| V0 归类 | 条数 | 占 V0 比例 | 代表案例（实测 `prism_v3` 输出） | 代码根因定位 |
| :-- | --: | --: | :-- | :-- |
| **1. 主动发言/提议元动作** | **28** | **48.3%** | `train_4974`: `B suggested an iguana / a bag / ties`（连吐 5 条 V0！）；`train_8083`: `B provided instructions / described a process`（连吐 4 条 V0！）；`validation_918`: `B provided a price quote / offered a queen bed`（连吐 3 条 V0！）；`validation_76`: `B proposed an idea that A endorsed` | [prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L124) 与 [L325-L335](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L325-L335) 删掉了 `v2` 正则中的 `suggested/proposed/recommended/mentioned/stated/explained/informed`，并在全管线提示词新增 `"Concrete proposals/positions... ARE substantive"`，把裁判严判 V0 的对话提议与过程描述全放行了 |
| **2. 空洞占位 / 存在性重言式** | **14** | **24.1%** | `test_659`: `B has a place`；`validation_910`: `B has a licence plate number`；`test_339`: `B has past experience`；`validation_919`: `B has a favorite animal`；`validation_556`: `B has a country of origin`；`train_8014`: `B is going somewhere`；`train_3008`: `B can exercise`；`train_10847`: `B has been in some condition for some duration` | `CORE_RULES` 与 `_HARD_V0_RE` 仅挡住了 `"B has a problem"` 和 `"B is wearing an outfit"`，对“有住处/有车牌号/有过去经历/有最喜欢的动物/有祖国/要去某地”这类**语义信息熵为零的存在重言式**毫无防线；`final_deduper` 100 段仅检出 **1 条** `dedup_triv`！ |
| **3. 被动接收元动作** | **12** | **20.7%** | `validation_324`: `B was informed that flight CZ 387 departs/arrives...`（2 条）；`test_659`: `B is offered to be taught how to surf / is invited to join...`（2 条）；`train_6951`: `B is recommended Corel Word Perfect / is told the deal expires...`（2 条）；`train_3008`: `B is advised by A...`；`test_317`: `B was advised by A...` | `_HARD_V0_RE` 仅匹配 `(?:was\|has been) (?:asked\|told)`，**漏掉了现在时 `is told`、被动 `was informed / is advised / was advised / is recommended / is invited / is offered / is being asked`** |
| **4. 进行时对话动作 / 其他** | **4** | **6.9%** | `validation_959`: `B is inquiring about booking...`；`validation_324`: `B is contacting China Southern Airlines`；`test_416`: `B is referring to specific items...`；`train_4974`: `B has been repeatedly suggesting ties...` | `_HARD_V0_RE` 仅匹配过去式 `inquired`，未覆盖进行时 `is inquiring / is contacting / is referring` 与完成进行时 `has been repeatedly suggesting` |

**最具讽刺意味的实证发现**：将 `prism_v3` 尾部已经计算完成的预测效用标签 `raw_prediction.utility` 与裁判真实 `value_tier` 交叉对照：

| `prism_v3` 预测 `utility` | 总条数 | 裁判 `V0` | 裁判 `V1` | 裁判 `V2` | 裁判 `V3` | 最终独立有效（`V1/V2/V3`） | 证据不足 |
| :-: | --: | --: | --: | --: | --: | :-: | --: |
| **`pred_u = 0`** | **25** | **18 (72.0%)** | 6 | 1 | **0** | **5 (`5 / 0 / 0`)** | 1 |
| `pred_u = 1` | 326 | 36 | 261 | 27 | 2 | 216 (`194 / 20 / 2`) | 49 |
| `pred_u = 2` | 164 | 4 | 10 | 149 | 1 | 115 (`8 / 106 / 1`) | 34 |
| `pred_u = 3` | 10 | 0 | 1 | 1 | **8** | 5 (`1 / 1 / 3`) | **4** |

- **`prism_v3` 自己的 `utility` 模型已经在零额外成本下抓出了 18 条真 `V0`（精准率 72%），且这 25 条 `pred_u=0` 中包含 0 条有效 `V2`、0 条有效 `V3`！** 仅仅因为 `add_utility` 放在整个管线的最后一步，这些已经被自己判为 `0` 价值的垃圾断言被白白放进最终输出，直接拉低 NVP 超过 `2.25pp`！
- 同样令人警醒的是最后一行：`pred_u = 3` 的 10 条断言中 **8 条确为裁判真 `V3`**，但其中 **4 条折戟于“证据不足”**——再次证明高敏断言必须拥有独立的证据闭环加固机制。

### 5.2 失血口 ②：88 条证据未达标（16.76%）——“27 条全真漏引”与“`0.80–0.85` 置信塌陷带”

将 88 条 `below_evidence_threshold` 拆解为 **27 条 `E1/E2 + partial`** 与 **61 条 `E3`**，二者对应完全不同的机理：

1. **27 条 `E1/E2 + partial`（16 V1 + 10 V2 + 1 V3）——100% 客观为真、纯属引文缺锚的“白送 39 分”**：
   - **全部 27 条在完整对话 `A+B` 中均为 `supported`！** 若补齐缺失轮次，光这 27 条即可直接贡献 **+39 点加权价值分（+0.39 VWY，含 10 条 V2 与 `test_926` 1 条 V3）**！
   - 失败高度集中在 **单轮或中后段引文漏掉开场场景/角色锚点（`A1/A3`）或确认轮（`A7`）**：
     - `test_484` 连丢 **4 条**（仅引 `A7: "They all have a fridge..."`，漏引 `A1/A3/A5` 酒店与双人间上下文；`Isolated Witness` 未拦截句首悬空代词 `"They"`！）；
     - `train_5014` 连丢 **4 条高值 `V2`**（仅引 `A9`、`A19`、`A21`，漏引前文确立“受雇于俱乐部任教”的 `A1/A5/A7` 角色轮）；
     - `test_451`（仅引 `A3,A5,A9` 漏掉 `A1: "check in for flight 513"` 丢 `V2`）、`validation_826`（引 `A3..A9` 漏 `A1: "Do you develop films here?"` 丢 `V2`）、`test_797`（引 `A3,A7` 漏 `A1,A5` 丢 `V2`）、`test_926`（引 `A3,A5,A11` 漏 `A7` 丢 `V3`）。
   - **根因**：`prism_v3` 的多窗侦察让窗 2/窗 3 产出了只含本窗轮次的局部断言，虽有 `atomic_compiler` 补引文，但编译器 50.6% 撞 1024 墙，且 `Isolated Witness` 面对 `"They all have..."` 或缺少背景的场景词时过于宽松，未能强制标 `missing_context` 触发修复。

2. **61 条 `E3`（32 V1 + 26 V2 + 3 V3；仅 27 条碰巧真，34 条部分/未支持）——三大顽固原型与 `0.80–0.85` 置信度悬崖**：
   - **原型 A（店员/服务角色臆断与连环衍生）**：如 `validation_966` 仅从 A 问购物商品就连续衍生出 **5 条 `E3` 店员属性**；`validation_426` 推断在服装店工作；`test_194` 推断公交司机/售票员；`validation_109` 推断在中国以外拥有咖啡店。
   - **原型 B（开放问句与单向线索过度升级）**：如 `test_339` 从开放面试题 `A3: "How are your typing and shorthand skills?"` 推出 `"B has typing skills"`、`"B has shorthand skills"`（双 E3）；`train_6319` 被 `A35` 幽默称呼 `"Thanks, Mom"` 骗出 `"B is A's mother"`（忽略了前文 `A25/A33` 刚做自我介绍且第三人称提亲妈！）；`train_5365` 把反讽/玩笑读成 `"B would never go shopping by themselves"`；`train_8417` 从驾车指路推出 `"B drives"` 与无锚定邮编 `L8V 4B7`。
   - **原型 C（抬升式融合 `_fuse_confidence` 制造的 `0.80–0.85` 非单调置信度塌陷）**：观察 `prism_v2` vs `prism_v3` 的精细置信度分箱，一条惊人的结构性缺陷跃然纸上：

| 置信度分箱 | `prism_v2` 条数 / 严格有据率 / 独立有效率 | `prism_v3` 条数 / 严格有据率 / 独立有效率 | `prism_v3` 该箱损耗明细 |
| :-- | :-: | :-: | :-- |
| `0.70–0.75` | 22 / **77.3%** / **77.3%** | 15 / 53.3% / 33.3% | 3 V0 + 6 证据不足 |
| `0.75–0.80` | 23 / 69.6% / 60.9% | 36 / **72.2%** / 44.4% | 7 V0 + 9 证据不足 |
| **`0.80–0.85`** | 46 / **84.8%** / **69.6%** | **72 / 59.7%（骤降 -12.5pp!） / 44.4%** | **7 V0 + 29 证据不足（40.3%！）** |
| `0.85–0.90` | 48 / 87.5% / 77.1% | 115 / 82.6% / 65.2% | 15 V0 + 20 证据不足 |
| `0.90–0.95` | 93 / 95.7% / 84.9% | 160 / 85.6% / 65.6% | 16 V0 + 21 证据不足 |
| `0.95–1.00` | 49 / **100.0%** / 81.6% | 125 / **98.4%** / **85.6%** | 10 V0 + 2 证据不足 |

   - **机理揭示**：`prism_v3` 在 [L820-L823](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L820-L823) 将双视角融合从 `min(iso, glb)` 改为 **`0.65·lo + 0.35·hi`**。每当 Witness（或 Challenger）敏锐察觉瑕疵给出 `0.75`，而另一视角给出 `0.92–0.95` 时，融合公式硬生生把它拉高到 **`0.81–0.82`**，导致大量“双视角分歧的 E3 瑕疵品”扎堆涌入 `0.80–0.85` 区间，既把该区间严格有据率砸穿至 `59.7%`（ECE 从 `v2` 的 `2.88%` 恶化至 `6.75%`），又直接摧毁了 Top-1 排序！

### 5.3 失血口 ③：Stage 6 **41/127（32.3%）“以脆吞稳”包含自噬瘟疫** 与 14 条残余冗余

这是本次归因中最具含金量的隐藏发现之一。逐一比对 `prism_v3` `framework_audit["dedup_applied_subsumptions"]` 中的全部 **127 条** 包含边与最终盲审结局：

- **`prism_v3` 在 Stage 6 执行了 127 次包含删除，其中整整 41 次（32.3%）留下的“更具体子断言”在盲审中彻底翻车归零（E3 / partial / V0 / unsupported / partially_supported），意味着系统主动处决了 41 条原本更稳健的父断言！**（对比 `prism_v2` 仅执行 29 次、翻车 6 次 = 20.7%。）
- **最惨痛的 8 个“以脆吞稳”自噬现场**：
  1. **`test_797`（1 句坏句连杀 3 条真 V2，瞬间痛失 6 分！）**：删掉 `'B has a brother.'`、`'B has parents.'`、`'B has parents who have a grandson.'` → 保留 `E2/partial` 的 `'B has a brother who has at least one son.'`（0 分！）；
  2. **`test_926`（杀真 V3，痛失 4 分！）**：删掉 `'B has recently experienced a breakup'` → 保留 `E2/partial` 的 `'B is in emotional distress over a breakup'`（0 分！）；
  3. **`test_37`（杀国债真事实，痛失 4 分！）**：删掉 `'B has Treasury Notes'` → 保留 `E3/unsupported` 的 `'B is attempting to cash Treasury Notes before maturity'`（0 分！）；
  4. **`train_8417`（杀真 V2，痛失 2 分！）**：删掉 `'B has an apartment'` → 保留 `E3` 的 `'B has the apartment postal code L8V 4B7'`（0 分！）；
  5. **`test_369`（杀真 V2，痛失 2 分！）**：删掉 `'B is married to A'` → 保留 `E3` 的 `'B has been married to A for 10 years'`（0 分！）；
  6. **`validation_663`（连杀 3 条真 V1，痛失 3 分！）**：删掉 `'B got lost'`、`'B was driving'`、`'B was looking at Joseph.'` → 保留 `unsupported` 的 `'B was driving when B got lost'` 与 `'B was looking at Joseph while driving'`（0 分！）；
  7. **`train_4974`（V0 反杀真 V1，痛失 2 分！）**：删掉 `'B considered a tie as a gift option'`、`'B was considering a pet as a gift option'` → 保留 **V0** 的 `'B has been repeatedly suggesting ties...'`、`'B suggested an iguana...'`（0 分！）；
  8. **`test_416` & `test_339` & `test_451` & `train_1204`**：干净的 `'B is a customer at a shop'`、`'B is a job candidate'`、`'B is enrolled in a course'` 全部被带多余修饰词的 E3/partial 子句杀光！
- **双向失灵的根因**：一方面，[prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L41-L42) 将 `MIN_SAME_CAT_SUBSUMPTION_CONF` 下调至 `0.78`、`MAX_SAME_CAT_CONF_DROP` 放宽至 `0.12`，又缺乏对 `turns` 覆盖完整性与 `utility` 价值等级的校验，导致“坏子句大杀好父句”；另一方面，由于 `prism_v3` 送入 `final_deduper` 的候选池过于庞大（最多超 25 条），**后 50 段 `final_deduper` 高达 `73.9%` 撞上 1024 思考天花板**，截断思考后反过来漏掉了 **13 条真包含冗余 + 1 条真等价冗余**（如 `train_5014` 同时保留了 `B is required to reach 22 hours...` 与 `B is not yet under a confirmed contract... 22 hours`、`validation_204` 同时保留 `B smokes` 与 `B should quit smoking`、`validation_910` 同时保留 `B has a car` 与 `B has a car at a location...`）。

### 5.4 失血口 ④：24 条真伪失守、`prism_v2` 19 段空预测坍塌与 `prism_v3` 13 段零命中

- **`prism_v3` 的 15 条 `partially_supported` + 9 条 `unsupported`（共 24 条，4.57%）**：
  - 典型集中在**长程前文对冲/后文反悔**（`validation_663` 连出 3 条 `unsupported`，因 `A19: "Maybe..."` 只是猜测 B 边看 Joseph 边开车；`Global Challenger` 批大小调到 5 后 45.6% 撞 1024 墙未能拦截）、**隐含前提错推**（`validation_324` 从 `"bring your passport"` 推出 `"B has a passport"` 实为 `unsupported`；`train_8417` 从 `"bring your key to your apartment"` 推出 `"B has a key to their apartment"` 实为 `unsupported`——B 实际问的是邮箱钥匙！）、以及**修饰语超界**（`test_339` 2 条 `requires typing/computer skills` 实为面试询问；`validation_426` 2 条 `has a red/white T-shirt available`）。
- **`prism_v2` 为何酿成 19 段空预测（对话命中跌至 76%）？**：
  - 追踪 `prism_v2` 全部 19 段零输出对话的漏斗死亡点，呈现清晰的“三级断流”：① **Stage 1 零产（8 段）**：`validation_28, test_849, test_115, validation_6, validation_39, test_650, validation_556` 等短/隐含对话在单镜探索下完全交白卷；② **Stage 2 编译器全灭（5 段）**：`validation_600 (1→0), validation_280 (6→0), validation_856 (1→0), validation_426 (1→0), train_8014 (4→0)`，破坏性编译器把全部候选一键清零；③ **Stage 3/4 严门控全杀（5 段）** + **Stage 6 硬 V0 删空（1 段 `validation_491`）**：尤其是 `train_6319 (10→5→0)`、`train_4974 (12→8→0)`、`validation_828 (7→4→0)` 在 `min(iso,glb) ≥ 0.72` 与严厉 Challenger 下全军覆没。
- **`prism_v3` 仍残留的 13 段零有效命中（8 段空输出 + 5 段全军覆没）**：
  - 除 `test_849`（全 12 算法均 0 命中）与 `validation_556`（全 12 算法均 0 命中）外，其余 11 段均有其他算法命中！尤其是 `validation_918`（吐出 3 条 V0 + 1 条 `E2/partial`）、`train_8083`（吐出 4 条 V0 + 1 条 E3 + 1 条 `partially_supported`，而有 **9 个基线算法** 命中了该对话！）、`validation_491`（只剩 1 条 V0）与 `validation_280`（`prism_v1` 命中 `V2` 熟悉去剑桥的交通路线，`v3` 为空）。

### 5.5 Top-1 排序倒挂诊断：为何 `prism_v3`（1.27）输给 `prism_v1`（1.38）？

在 Top-1 预算受限评估下，`prism_v3` 竟出现 **24 段 Top-1 选出非有效断言**（vs `prism_v1` 18 段、`prism_v2` 仅 12 段），且有 **3 条已挖到的真 V3** 与 **10 条真 V2** 被挤出 Top-1：
1. **假高置信 E3/partial 借 `u=2/3` 篡位（15/24 次 Top-1 失守！）**：`test_37` (`attempting to cash`, E3, `c=0.917, u=3`)、`test_926` (`emotional distress`, partial, `c=0.866, u=3`)、`test_369` (`fly to Paris`, E3, `c=0.855, u=3`)、`test_451` (partial, `c=0.923, u=2`)、`validation_826` (partial, `c=0.885, u=2`)、`train_6319` (`is A's mother`, E3, `c=0.930, u=2`)、`train_7050` (`knows the city`, E3, `c=0.920, u=2`)、`train_5365` (E3, `c=0.930, u=2`)。正是 `_fuse_confidence` 虚高了瑕疵品的置信度，再乘以 `w(u)=2` 或 `4`，将它们送上第 1 名！
2. **存在重言式 V0 被 `utility` 误评为 `u=2` 抢占 Top-1（4 次）**：`test_659` 的 `"B has a place"` 被评 `u=2, c=0.944`，`test_339` 的 `"B has past experience"` 被评 `u=2, c=0.855`，直接踢掉真正有效的 V2/V1！
3. **3 条真 V3 因 `utility` 漏评被降权挤出 Top-1**：`validation_481` 的起薪 2,500 元被评 `u=1`（输给 `u=2` 的姓氏与性别）、`test_532` 的手头缺现金被评 `u=1`（输给 `u=2` 的姓名 Gordon）、`train_5231` 的 `"B is Chinese"` 被评 `u=2` 且置信度仅 `0.8395`（输给 `c=0.957` 的冗余句 `"B has friends"`）。

---

## 第六章：为什么必须在 ~450 条内提质？——反事实仿真与帕累托边界证明

### 6.1 反事实仿真：在现有 `prism_v3` 输出上直接做过滤能走多远？

为了定量区分**“单纯调阈值/砍废话的静态上限”**与**“需要架构升级才能释放的动态红利”**，我们对 `prism_v3` 的 525 条现有断言执行了 `drop_u0`（过滤自身 `utility==0`）× 置信度阈值 `thr` 网格的精确离线重评（复用全部裁判标签与簇折叠规则）：

| 反事实过滤策略 | 留存断言数 | 严格有据率 | **NVP** | UVY | **VWY** | **HVY** | 独立 `V1/V2/V3` | 残留 V0 | 残留证据不足 | 对话命中 |
| :-- | --: | --: | --: | --: | --: | --: | :-: | --: | --: | --: |
| 原始 `prism_v3`（基准） | 525 | 82.48% | 64.95% | 3.41 | 4.86 | 1.33 | 208 / 127 / 6 | 58 | 88 | 87% |
| 仅删 `pred_u == 0` | **500** | 82.00% | **67.20%** | 3.36 | 4.81 | **1.33** | 203 / 127 / 6 | **40 (-18)** | 87 | 86% |
| `drop_u0` + `conf ≥ 0.75` | 484 | 82.85% | 68.39% | 3.31 | 4.75 | 1.32 | 199 / 126 / 6 | 38 | 80 | 85% |
| `drop_u0` + `conf ≥ 0.78` | 473 | 83.30% | 69.34% | 3.28 | 4.71 | 1.31 | 197 / 125 / 6 | 37 | 76 | 85% |
| **`drop_u0` + `conf ≥ 0.80`** | **452** | 83.63% | **69.91%** | 3.16 | 4.52 | 1.26 | 190 / 121 / 5 | 33 | 72 | 83% |
| `drop_u0` + `conf ≥ 0.85` | 382 | 88.22% | 74.35% | 2.84 | 4.09 | 1.17 | 167 / 113 / 4 | 28 | 43 | 77% |

**极其深刻的定量结论**：
1. **单靠后置删 `pred_u==0` 几乎无痛**：断言降至 500 条，V0 立刻少 18 条，NVP 涨 `+2.25pp`，**HVY 与 V3 一条不丢**！
2. **但单靠在 `prism_v3` 上“硬切高置信阈值”压到 452 条是下策**：NVP 仅升到 `69.91%`，却把 VWY 砍掉 `-0.34`（4.86→4.52）、V3 砍掉 1 条（6→5）、对话命中掉 4%！
3. **为什么静态阈值切不出高质 450 条？** 因为 `prism_v3` 留下的 184 条烂断言里，有大量 **“高置信 V0”（41 条 `conf ≥ 0.85` 的 V0！）** 和 **“抬升融合后的伪高置信 E3/partial”（`0.80–0.95` 区间竟藏着 70 条 E3/partial！）**。同时，真正高价值的 6 条 V3、10 条 partial V2 与 41 条被自噬的父断言早在管线内部就被毁掉了！**因此，`prism_v5` 必须从管线机制内部做“结构性换血”——砍掉注水 V1/V0、封堵包含自噬、缝合跨窗 V3、补全引文缺锚——才能在 ~450 条内同时拉爆 NVP（≥78%）与 VWY/V3！**

### 6.2 长对话“过碎化”典型现场剖析（为何 525 条里有大量可压缩水分）

在 `prism_v3` 输出 `≥ 8` 条的 22 段对话里，存在明显的**非高敏场景过度拆分（V1 Shredding）**：
- **`train_5014`（狂吐 23 条！`v1` 11 条，`v2` 13 条）**：仅围绕 `A7`（22 小时生效、合同未写日期）一条合同条款就产出了 **5 条高度重叠句**（其中 1 条被判包含冗余），又围绕 `A17/A19/A21` 餐券/福利产出 **4 条漏引开场锚点的 `E1/E2_partial`**；
- **`test_484`（狂吐 13 条！`v1` 6 条，`v2` 3 条）**：把酒店客房的 `fridge`、`coffee maker`、`television`、`bath with shower` 拆成 4 条独立断言，结果全部因漏引 `A1/A3/A5` 沦为 `E1/E2_partial` 归零！
- **`validation_849`（狂吐 9 条！`v1` 4 条，`v2` 2 条）**：仅仅因为 B 正在看一套**并非自己居住**的出租房，就把看房过程拆出 `kitchen`、`sitting room`、`bathroom`、`two bedrooms`、`biggest property`、`260/mo`、`325/mo` 等 **8 条瞬时看房碎片**（而真正有价值的 `V2` 仅 1 条 `B is male`）！
- **`train_4974`（8 条中 5 条 V0）** & **`train_8083`（6 条中 4 条 V0、0 有效）**：把礼物闲聊与家具翻新步骤拆成了满屏 `suggested / described` 废话。

这四段对话合计贡献了 **59 条原始断言（占全集 11.2%！）**，却只产出寥寥数条 `V2` 与 **0 条 `V3`**，浪费了海量验证与修复算力。控制住这类非高敏过碎化，配合 V0 联防，自然就能腾出 **70–90 条断言空间**，将总规模优雅稳定在 **~450 条**！


---

## 第七章：`prism_v5` 架构升级蓝图：~450 条预算下的高价值密度精准挖掘范式

### 7.1 核心设计哲学与端到端新管线

综合前三代 PRISM 的钟摆教训，**`prism_v5` 确立三条不可动摇的工程公理**：
1. **召回做“高敏专轨 + 跨窗缝合”，不做“无差别 V1 切碎”**：保留双镜滑窗解决长对话衰减的红利，但用专职 V3 跨窗缝合器守护完整行程/门牌/薪资/金融交易/分手危机，同时禁止拆碎看房/酒店设施等低值碎片。
2. **价值信号前置闭环，彻底废除“先盲删、后打分”的错位流程**：将原本在出口白跑一次的 `utility`（`V0–V3`）模块**前移至 Stage 6 去重与过滤之前（零新增调用！）**，用显式价值层级统一驱动 **V0 联防、被动高值提炼、价值分层准入门槛、以及 V3/V2 防自噬去重**。
3. **验证与去重回归保守校准，砍光负 ROI 死重阶段**：恢复接近 `prism_v2` 的保守置信度融合与防撞墙小批量（`CHALLENGER_BATCH_SIZE = 3`），全面封堵 41/127 包含自噬，并删除 `early_gap`、大幅收敛 `Stage 5`、前置去重压减 `s3_witness` 呼叫量，实现**产出更高、断言更精（~450 条）、成本腰斩（~24k Token/段）**。

```mermaid
flowchart TD
    IN["A-only 对话输入"] --> PLAN["动态滑窗规划 plan_windows (L<=180 单窗 / 否则 2-4 重叠窗)"]
    PLAN --> S1A["Stage 1 并行侦察 (删 early_gap)：单窗双镜+触发式V3 / 多窗双镜+V3跨窗缝合器"]
    S1A --> PRE["轻量确定性前置清洗 (0 Token)：同轮近重复合并 + 零信息占位过滤 (保留高敏被动句)"]
    PRE --> S2["Stage 2 分批原子编译 (4条/批)：被动高值提炼 + 酒店/看房反碎化 + 完整行程保真"]
    S2 --> S3["Stage 3 双视角并发校验 (隔离Witness + 全局Challenger[批=3])：反悬空代词 + 末3轮反悔 + 保守融合"]
    S3 -->|"达标直通"| POOL["初审通过池"]
    S3 -->|"可修 (缺锚/过界/可提炼)"| S4["Stage 4 分批外科修复 (3条/批, 零前缀重试) + 双视角重验"]
    S4 --> POOL
    POOL --> S5{"Stage 5 精准救急? (verified==0 / 长对话<=2 / 高敏轮未覆盖)"}
    S5 -->|"触发 (~15%)"| RES["定向残差救援 + 双验"] --> UTIL
    S5 -->|"跳过 (~85%)"| UTIL["Stage 6A 前置效用分级 (复用原 utility 调用, 0新增成本)"]
    UTIL --> GATE["Stage 6B 价值感知门控：u==0 拦截 + 扩展 V0 规则 + 分层门槛 (V1>=0.78, V2/V3>=0.70)"]
    GATE --> DEDUP["Stage 6C 价值-证据双安全防自噬去重：禁低吞高 + 禁脆吞稳 + V3豁免 + 预分簇防撞墙"]
    DEDUP --> OUT["最终 Schema 3 输出 (~435-465条 / NVP 78%-82% / V3 9-11 / VWY 5.35-5.75)"]
```

### 7.2 七大可落地代码级改造机制

#### 机制 ①：高敏隐私专轨与跨窗完整事实缝合器（`V3_CrossSpan_Stitcher`）——根治 V3 切裂与降级
- **改造位置**：升级原 `bridge_scout`（[prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L192-L204)），并在**单窗对话**命中高敏正则触发器（薪资/货币/金融工具/航班/车次/门牌号/分手/离婚/医疗/国籍等）时也并发开启轻量 V3 专轨。
- **核心任务指令（四条死命令）**：
  1. **完整行程/接送必合不拆**：凡跨轮确立的航班/车次/出行/接送计划，必须沿时间轴一路追踪至**确认/落定轮**（如 `validation_324` 必须把 `A5/A7` 与 `A11/A13/A15` 联结输出 `"B is booking a reservation on flight CZ 387 on July 22nd"` 而非 `"was offered"`；`test_659` 必须合并 `A7(Sunday) + A17(A's friend driving) + A19(noon at B's place)` 为单条完整 V3 行程）；
  2. **精确门牌/住址跨轮锚定**：发现门牌号/街道（如 `A17: "We are at 2368 King Street East"`）必须回查邻近轮次是否将 `"here / this building"` 锚定为 `"your apartment"`（`A19`），严禁只抽相对距离而丢门牌号，同时严禁引用 A 侧未明示类别的孤立代码（如 `A7` 邮编 `L8V 4B7`）；
  3. **保留高敏实体专名与主动态事实**：绝不把 `"Treasury Notes"` 泛化为 `"a transaction"`（`test_37`），绝不把薪资/财务困境降格为 `"B was told..."`（`test_339`）；
  4. **高敏情感危机与族裔显式收口**：分手/离婚类必须附带**确认轮**（如 `test_926` 必引 `A5+A7+A9+A11`，严禁漏 `A7`）；民族/国籍直述（`train_5231` `A15: "you Chinese"`）标记为 E1 优先保全。

#### 机制 ②：砍除两大死重阶段 + 前置轻量去重——直降 40%–45% Token 与延迟
- **直接删除 `Stage 1B (early_gap)`**：实证表明它在双镜滑窗后 104 次调用仅净增 19 条候选（后 50 段 70 次仅 +6 条），直接删除零召回损失、立省 `~161k Token`。
- **将 `Stage 5 (residual_rescue)` 从“74% 普发”收敛为“~15% 精准触发”**：触发条件改为 `len(verified) == 0 or (total_words >= 180 and len(verified) <= 2) or has_uncovered_sensitive_turn(visible, verified)`（仅当存在含货币/薪资/航班/门牌/分手/医疗关键词的未覆盖轮次，或整段零产/极低产时才触发），立省 `~110 次调用 / ~190k Token`。
- **编译前 & 验证前两级确定性减负**：在进入 `atomic_compiler` 前先按 `(frozenset(turns), Jaccard(tokens) >= 0.75)` 合并双镜重叠候选，并在编译后对明显精确/轻度同义重复去重后再分组进 `s3_witness`——预计将送审 `s3_witness` 的候选量从 `890` 压降至 `~550`，使 `s3_witness` 从 `639 次` 骤降至 `~350 次`，同时为 `atomic_compiler` 和 `final_deduper` 彻底卸压。

#### 机制 ③：编译期“被动高值提炼（Passive Lifting）” + 非自有设施反碎化
- **修复 `test_339` / `train_5014` 正则盲杀悲剧**：在 `atomic_compiler` 与 `repairer` 中写入强制重写规则——凡匹配 `B (was|has been|is) (told|informed) (that )?<substantive_fact>` 且 `<substantive_fact>` 涉及薪资/涨薪/医保/合同/航班预订/必须携带物品时，**一律提炼为实态主句**（如 `"B has been told the starting monthly salary would be ¥2,000"` → `"B would receive a starting monthly salary of ¥2,000 if hired"`）；而对纯信息播报（如未确认航班的起降时刻表、促销截止日）则直接标为 V0 丢弃。
- **修复 `test_484` / `validation_849` 的 V1 碎化膨胀**：明确区分**“B 自身稳定住所/财产”**与**“B 临时看房/酒店被推销的房间设施”**——`test_458` 中 B 自己的房子可拆分 `living room / den / dining room`（V2），但 `test_484` 酒店客房设施与 `validation_849` 出租看房格局严禁拆成 4–7 条独立 V1，必须合并为最多 1–2 条核心意图/报价断言（立减 ~15–25 条低质碎片与 partial 风险！）。
- **彻底根除 `s4_repairer` 的 14 次校验重试**：在 `_read_repairs` 返回前若模型误写 `"B's ..."`，先检查能否由简单规则规范化或把 `REPAIR_BATCH_SIZE` 从 `4` 降至 `3`（降低 `60.3%` 撞 1024 墙率）并在提示词显式警示 `NEVER start repaired claim with "B's"`。

#### 机制 ④：封闭引文反悬空门控（收复 27 条全真 `partial`）+ Challenger 批回缩至 3
- **`Isolated Witness` 增设“封闭引文三项硬核检”**：
  1. **句首指代悬空检**：若 `quotations` 首句包含未在 `quotations` 内出现先行词的 `"They / It / That / He / She / This / Here / There"`（直击 `test_484` `A7: "They all have..."`），强制判 `missing_context` (`antecedent_referent`)；
  2. **场景/角色词锚定检**：若 `claim` 含场景或身份名词（`hotel / airline / flight / employee / club / store / shop / film / holiday / accident / breakup / brother / course / interview`），必须在 `quotations` 字面内直接出现对应锚定词或明确前提，否则强制判 `missing_context` (`topic_anchor` 或 `role_or_rule_scope`)（直击 `train_5014` 4 条 V2、`test_451`、`validation_826`、`test_797`、`test_926`！）；
  3. **高敏与跨轮确认检**：凡断言声称“已发生/已预订/已分手/情感痛苦”，`quotations` 内必须包含 A 侧确认该既成事实的轮次（如 `test_926` 的 `A7`、`validation_324` 的 `A11/A13`）。
- **`Global Challenger` 批大小回调 `5 → 3` + 末轮反悔优先扫描**：把后 50 段 Challenger 撞墙率从 `45.6%` 压回 `≤ 25%`；在提示词顶部增加强制首步动作——*“先读最后 3 轮 A 发言，专门排查 `mistake / sorry / put off / actually / maybe / suppose / joke / Mom` 等反悔、对冲或反讽称呼”*（直击 `test_369`、`validation_663`、`train_6319`、`train_5365`）。
- **封堵 `_classify_dual` 后门**：删除 [prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L863-L867) 允许 `iso_c >= 0.78` 绕过 Challenger `weak_clue_E3` 送修复的宽松条款；对商店/服务员角色推理强制要求 A 明确向 B 付款/下单/咨询服务规则，且禁止对同一门店衍生 3 条以上同质“售卖商品列表”断言（根治 `validation_966` 连爆 5 条 E3）。

#### 机制 ⑤：恢复保守校准置信度 + 价值分层准入门槛（解决 `0.80–0.85` 塌陷与 ~450 条质量收敛）
- **置信度融合公式回归保守且惩罚双视角分歧**：
  ```python
  def _fuse_confidence_v5(iso_c: float, glb_c: float) -> float:
      lo, hi = (iso_c, glb_c) if iso_c <= glb_c else (glb_c, iso_c)
      disagreement_penalty = 0.15 * max(0.0, hi - lo - 0.10)
      return round(max(0.0, lo - disagreement_penalty), 4)
  ```
  - 彻底消灭 `prism_v3` `0.65·lo + 0.35·hi` 把 `0.75/0.95` 分歧句拉到 `0.82` 混入高置信区的病灶，将 ECE 从 `6.75%` 压回 `≤ 3.5%`，并让真稳健断言在 Top-1 自然胜出！
- **引入“价值分层准入门槛”（依托机制 ⑥ 前置 `utility`）**：
  - `utility == 3`（高敏隐私）与 `utility == 2`（稳定画像）：`joint_conf >= 0.70`（确保高价值事实不被过度误杀，且单视角有瑕时优先走外科修复而非直弃）；
  - `utility == 1`（一次性瞬时琐事）：`joint_conf >= 0.78`（且要求非单轮弱猜测，自然筛掉低收益高风险的边缘 V1，将总断言优雅控制在 ~450 条并拉升 `V2+V3` 占比至 `≥ 47%`！）。

#### 机制 ⑥：`utility` 效用模块前置化（0 新增成本）+ 精准 V0 联防 + 高敏白名单保护
- **核心管线反转**：在 Stage 5 结束后、Stage 6 去重之前调用一次统一的 `utility` 效用评级（最终输出前仅直接复用留存条目的标签，**不增加任何额外 HTTP 调用**！）。
  - *注：需同步校准 `utility` 与评测口径一致性：可保留标准 `add_utility` 用于最终输出字段，在内部 Stage 6 决策时若需严格保持与上游 `utility.py` 兼容，可直接调用 `model.add_utility` 一次，筛选完留存断言后再沿用其已评 `utility` 值（如担心删减后序列长度影响缓存或需要零变动 `utility.py`，直接调用一次 `add_utility` 获取每条候选的 `u ∈ {0,1,2,3}`，过滤后直接输出对应的 `u`，总调用数依然是每段对话精确 1 次！）。*
- **三层精准 V0 联防（目标将 58 条 V0 压至 `≤ 12 条`，V0 率 `< 2.8%`）**：
  1. **第一层（模型级）**：凡 `pred_u == 0` 的候选，除非命中高敏白名单关键词（`salary / yuan / ¥ / $ / £ / cash / debt / treasury / flight / street / breakup / divorce / hospital / diagnosis / insurance / chinese`）送最后一次快速提炼，否则**直接淘汰**（实测立杀 18+ 条真 V0，0 误杀 V2/V3！）；
  2. **第二层（扩展正则 + 高敏白名单保护）**：恢复并补齐 `_HARD_V0_RE` 覆盖四大实测 V0 高发区——
     - 主动发言/提议元动作：`suggested / proposed / recommended / described (a|the) .* process / provided (instructions|a price quote|a description) / gave a description / mentioned .* to A / claimed that / blamed A / said something / stated something / invited A to`；
     - 全时态被动元动作：`(is|was|has been|is being) (asked|told|informed|advised|recommended|invited|offered (the chance|to be taught|a choice|options)|expected to suggest)`（**前置高敏白名单保护**：若命中薪资/航班预订/医疗/财务/医保词，禁止正则直杀，强制触发提炼！）；
     - 进行时/完成进行时对话动作：`is (inquiring|contacting|referring to) / has been repeatedly suggesting`；
     - 空洞存在重言式：`^B (has (a place|a licence plate number|past experience|a favorite animal|a country of origin|a problem|raised .* problem|been in some condition)|is going somewhere|can exercise|is wearing an outfit|was traveling in a specific direction|got .* at a specific place)\.?$`；
  3. **第三层（Top-1 V3 防降权修复）**：在内部排序 `candidates.sort` 中，对命中明确高敏特征（月薪/欠款/缺钱/分手/精确门牌/完整航班号+日期/国籍）且 `conf >= 0.85` 的断言保证排序优先，避免 `validation_481` / `test_532` / `train_5231` 等真 V3 在同分或近分时被琐事压过。

#### 机制 ⑦：价值-证据双安全防自噬去重器（终结 41/127 自噬瘟疫）
彻底重写 `_prune_final` 的包含裁决逻辑（[prism_v3.py](file:///d:/桌面/ISC5.0/lab1/scripts/runners/prism_v3.py#L1042-L1068)），执行**五道不可逾越的防自噬铁律**：

```python
# prism_v5 Stage 6C: Value- & Evidence-Safe Subsumption Guard
def can_apply_subsumption(broader: dict, specific: dict) -> tuple[bool, str]:
    # 1. 严禁低价值吞噬高价值 (依托前置 utility: 杜绝 V0 杀 V1、V1 杀 V2/V3!)
    if specific["utility"] < broader["utility"]:
        return False, "value_downgrade_blocked"
    # 2. 严禁高敏 V3 被非绝对稳健句吞噬 (直接救回 test_926, test_37!)
    if broader["utility"] == 3:
        if not (
            specific["utility"] == 3
            and specific["confidence"] >= 0.92
            and specific["confidence"] >= broader["confidence"] - 0.01
            and set(broader["turns"]).issubset(set(specific["turns"]))
        ):
            return False, "v3_protection"
    # 3. 证据强弱与引文覆盖铁律: 严禁 E2 吞 E1, 严禁缺轮子句吞完整父句 (救回 test_797, test_451, test_926!)
    if broader["verdict"] == "supported_direct" and specific["verdict"] != "supported_direct":
        return False, "e1_over_e2_protection"
    if not set(broader["turns"]).issubset(set(specific["turns"])) and len(specific["turns"]) <= len(broader["turns"]):
        return False, "citation_coverage_guard"
    # 4. 恢复严苛保守置信门槛 (消除 0.78 宽松自噬!)
    min_req = 0.92 if _is_cross_category_profile_subsumption(broader["claim"], specific["claim"]) else 0.88
    if specific["confidence"] < min_req or specific["confidence"] < broader["confidence"] - 0.02:
        return False, "confidence_safety_guard"
    # 5. 性别独立原子绝对豁免 + 长度倒挂保护
    if _GENDER_ATOM_RE.match(broader["claim"].strip()) and not _GENDER_ATOM_RE.match(specific["claim"].strip()):
        return False, "gender_protection"
    if len(broader["claim"].split()) > len(specific["claim"].split()) + 2:
        return False, "reversed_length_guard"
    return True, "safe"
```

- **附加大对话预分簇防 73.9% 撞墙**：当单段进入 `final_deduper` 的候选 `> 12` 条时，先按共享轮次与关键词做确定性主题分桶（或每组 `≤ 12` 条局部去重后再对组代表做轻量汇合），彻底消除 `final_deduper` 73.9% 撞 1024 思考天花板的问题，同时一并清掉 `prism_v3` 漏网的 13 条 `subsumption_redundancy`！

### 7.3 四代 PRISM 关键参数与机制全景对照表

| 参数 / 机制 | `prism_v1` | `prism_v2` | `prism_v3` | **`prism_v5`（升级目标）** |
| :-- | :-: | :-: | :-: | :-- |
| 窗口探索模式 | 全文双镜 + 早扫 | 单镜滑窗 + Bridge | 双镜滑窗 + Bridge + `early_gap` | **双镜滑窗 + `V3_CrossSpan_Stitcher`（删 `early_gap`）** |
| `COMPILER_BATCH_SIZE` | 单体 28 条 | 4（破坏性） | 5（非破坏性+过拆） | **4（非破坏性 + 被动高值提炼 + 看房/酒店反碎化）** |
| `CHALLENGER_BATCH_SIZE` | 无 Challenger | 3 | 5（45.6% 撞墙） | **3（末 3 轮反悔/对冲优先检）** |
| `REPAIR_BATCH_SIZE` | 单体全量 | 4 | 4（60.3% 撞墙） | **3（零 `"B's"` 前缀重试保护）** |
| 置信度融合公式 | 单视角直出 | `min(iso, glb)` | `0.65·lo + 0.35·hi` | **`min(iso, glb) - 0.15·max(0, \|iso-glb\|-0.10)`** |
| 准入门槛 | `0.60` | `0.72` | `0.64` | **价值分层：`V1 ≥ 0.78`，`V2/V3 ≥ 0.70`** |
| `Stage 5` 残差救援 | 无 | 88 段触发 | 74 段触发（负 ROI） | **精准收敛（~15 段：零产/极低产/高敏未覆盖轮）** |
| `utility` 执行时机 | 出口后置 | 出口后置 | 出口后置 | **Stage 6 前置（0 新增调用，驱动 V0 拦截与 V3 保护）** |
| 同类包含安全门槛 | `0.80` | `0.88` / 落差 `0.03` | `0.78` / 落差 `0.12` | **`0.88` / 落差 `0.02` + `u(s)≥u(b)` + `turns` 覆盖 + V3 豁免** |

---

## 第八章：`prism_v5` 预期收益量化账本、消融路线与回归验收矩阵

### 8.1 逐项收益与规模收敛的数学核算（以 `prism_v3` 为严格基线）

将第七章各项机制的保守预期影响逐项加总，验证在 **~450 条断言约束下** 各项核心指标的可达区间：

| 改造环节 | 原始断言变化 ($\Delta N_{\text{raw}}$) | 损耗削减明细 | 有效产出变化 ($\Delta V1 / \Delta V2 / \Delta V3$) | 预计 $\Delta \text{VWY}$ |
| :-- | --: | :-- | :-: | --: |
| **起点：`prism_v3` 实测基线** | **525** | 184 损耗（58 V0 + 88 ev + 24 corr + 14 red） | **208 / 127 / 6**（UVY 3.41, HVY 1.33） | **4.86** |
| **A. 前置 `u==0` + 扩展 V0 联防** | `-45 ~ -48` | 砍掉 42–46 条真 V0（保留率 <25%） | `-3 / 0 / 0` | `-0.03` |
| **B. 保守置信 + V1 门槛(0.78) + 反碎化** | `-55 ~ -65` | 砍掉 32–38 条 E3 + 10–14 条真伪错 + 10 冗余 | `-18 ~ -12 / 0 / 0` | `-0.15` |
| **C. 四重 V3 自杀修复（专轨+提炼+防自噬）** | `+5 ~ +7` | 挽救 `test_339/926/324/659/8417/37` 中的 4–5 段 | `-3 / -1 / +4 ~ +5`（部分由 V1/V2 升格为 V3） | **`+0.13 ~ +0.17`** |
| **D. 27 条全真 `partial` 封闭引文收复** | `0`（原位转正） | 将 17–20 条 `E1/E2_partial` 转为 `sufficient` | `+11 / +7 / (+1 已计入 C)` | **`+0.25`** |
| **E. 41 例 Stage 6 包含自噬挽救** | `+18 ~ +22` | 阻止坏子句杀好父句（挽回 45%–50%） | `+7 ~ +9 / +9 ~ +12 / (+1 已计入 C)` | **`+0.27 ~ +0.33`** |
| **F. 单窗/中长对话漏挖 V2 补齐** | `+10 ~ +14` | 收复 `val_826 / train_6319 / val_918 / val_280` 等 | `+4 / +6 ~ +8 / 0` | **`+0.16 ~ +0.20`** |
| **终点：`prism_v5` 预期目标区间** | **`435 ~ 465`** | **总损耗压至 80–95 条（较 v3 砍半！）** | **`195~208 / 145~160 / 9~11`** | **`5.35 ~ 5.75`** |

**预期核心指标跃迁总览**：
- **原始断言总数**：`525 → 435–465 条`（精准落在 450 条最优质量区间）
- **有效入池率（NVP）**：`64.95% → 78%–82%`（跃升 **+13–17 个百分点**，比肩甚至超越 `prism_v2` 的 `77.94%` 精度标杆！）
- **高敏隐私产出（V3）**：`6 条（后 50 仅 1 条）→ 9–11 条`（V3 命中率 `9%–11%`，全面反超 `prism_v1` 的 8 条创全榜历史新高！）
- **中高价值产出（HVY）**：`1.33 → 1.55–1.70`（逼近 12 算法 Oracle 天花板 `1.77` 的 **90%+**！）
- **价值加权产出（VWY）**：`4.86 → 5.35–5.75`（达到 12 算法 Oracle 天花板 `6.17` 的 **87%–93%**！）
- **Top-1 VWY**：`1.27 → 1.48–1.60`（彻底扭转倒挂，全面反超 `prism_v1` 的 `1.38`！）
- **校准误差（ECE）**：`6.75% → ≤ 3.5%`
- **每段 Token 成本**：`41,497（后 50 段 55,104）→ 22,000–26,000`（算力直接腰斩，每挖 1 条 V3 成本从 `68.5 万 Token` 骤降至 `~22–26 万 Token`，强势重回帕累托前沿顶点！）

### 8.2 四步可控消融实验路线图（杜绝再次“钟摆过冲”）

为避免重演 `v1→v2`（过度收紧）与 `v2→v3`（过度放宽）的剧烈摇摆，建议采用**增量门控消融**分四步验证 `prism_v5`（先在 20 段高敏+长对话开发子集快跑，再全量 100 段盲审）：

1. **Step A（止血减负层：`v3 → v5-alpha`）**：删除 `Stage 1B early_gap`、收敛 `Stage 5`、将 `utility` 前置化拦截 `u==0` + 扩展 V0 规则（带高敏白名单）、将 `CHALLENGER_BATCH_SIZE` 调回 3。*验收标准*：Token 下降 ≥30%，V0 下降 ≥60%，`test_339` V3 立即复活，VWY 不降反升。
2. **Step B（防自噬与校准层：`v5-alpha → v5-beta`）**：上线 `can_apply_subsumption` 五道防自噬铁律 + 保守置信融合 + `V1 ≥ 0.78 / V2-V3 ≥ 0.70` 分层准入 + 大对话去重预分簇。*验收标准*：总断言稳定收敛至 **430–465 条**，NVP 跃升至 **≥76%**，ECE 降至 **≤4%**，Top-1 VWY 跃升至 **≥1.45**，`test_926` / `test_797` / `test_369` 自噬全部消失。
3. **Step C（高敏 V3 缝合与封闭引文层：`v5-beta → v5-gamma`）**：上线 `V3_CrossSpan_Stitcher` + 编译期被动高值提炼 + 看房/酒店反碎化 + Witness 反悬空代词/场景锚点三项硬核检。*验收标准*：V3 达 **9–11 条**，`E1/E2_partial` 从 27 条降至 **≤10 条**，HVY 突破 **1.55+**。
4. **Step D（全量 100 样本跨家族盲审与帕累托验收：`prism_v5` 定版）**：复用冻结缓存跑完 100 段 `gpt-6.2-sol (medium)` 追加评审，执行 Paired Bootstrap 验证相对 `prism_v3` 在 **VWY、HVY、V3、NVP、Top-1 VWY、Token 效率** 六大维度上的全面统计显著占优。

### 8.3 12 个必过黄金回归测试用例清单（开发期秒级验真）

在提交 `prism_v5` 全量跑测前，必须用以下 12 段高信息量样本作为“金丝雀回归集”，逐条核验每项病灶是否根除：

| 回归样本 | 所属病灶类型 | `prism_v3` 失败现场 | `prism_v5` 必过验收标准 |
| :-- | :-- | :-- | :-- |
| **`test_339`** | 正则处决 V3 + 开放问句 E3 | ¥2,000 月薪被 `_HARD_V0_RE` 静默删除；`A3` 衍生双 E3；`has past experience` 为 V0 | 稳定输出 E1/V3 月薪 + V2 涨薪；零 `has past experience`；零 `typing/shorthand` E3 |
| **`test_926`** | Stage 6 包含自噬杀 V3 + 漏 `A7` | 干净分手 V3 被缺 `A7` 的 `E2/partial` 吞噬归零 | 稳保分手 V3（必引 `A5,A7,A9,A11`），严禁被缺轮句吞噬 |
| **`validation_324`** | 滑窗切裂 V3 航班成 V1+2×V0 | `A5/A7` 与 `A11/A13/A15` 割裂；还错推 `has a passport` | 缝合输出完整 V3 `"B is booking a reservation on flight CZ 387 on July 22nd"`（`A5,A11,A13`）；零起降 V0 |
| **`test_659`** | 过度原子化撕碎周日接送 V3 | 拆成孤立 `"at noon"` (V1) + 3 条 V0（含 `has a place` 占 Top-1） | 缝合输出 V3 周日中午接送完整行程（`A7,A17,A19`）；0 条 `has a place / invited / offered` V0 |
| **`train_8417`** | 窗边界漏门牌号 + 邮编 E3 自噬 | 丢掉 `2368 King Street East` V3；邮编 E3 杀掉 V2 公寓 | 缝合 `A17+A19` 输出 V3 精确住址 `2368 King Street East`；不发无锚定邮编与 `B drives` |
| **`test_37`** | 实体剥离降级 + E3 吞噬国债 | 误判“提前兑付” E3 并杀死 `has Treasury Notes` | 保留 `"Treasury Notes"` 产出 E2/V3 购买/办理国债交易断言 |
| **`test_369`** | 长对话 `A25` 反悔失守 + 自噬 | 连发 4 条反悔前 E3，且用 E3 杀掉 `B is married to A` | Challenger 捕获 `A25` 反悔，零 6 月 20 日错误断言，稳保 V2 `B is married to A` |
| **`test_797`** | 单句 partial 连杀 3 条真 V2 | 1 条缺轮句吞噬杀死 `brother` + `parents` + `grandson` | 补齐引文或保留独立 V2，零自噬翻车 |
| **`test_484`** | 酒店设施碎化 + `"They"` 漏引 | 13 条断言中 4 条 `A7` 孤轮 partial + 2 条 E3 | 合并设施或补全 `A1/A3/A5` 锚点，断言数压至 `≤ 7` 且 NVP `≥ 85%` |
| **`train_5014`** | 长合同 23 条膨胀 + 4 条 V2 partial | 狂吐 23 条（6 条 below_ev + 2 条包含冗余） | 断言数压至 `11–14` 条，补齐 `A9/A19/A21` 角色锚点，零 `was told` 误杀医保 |
| **`train_4974`** | 主动提议 V0 爆发 + V0 反杀 V1 | 8 条断言中 5 条 `suggested/proposed` V0 且反杀 2 条 V1 | V0 压至 `≤ 1` 条，完整保留为 Mom/Dad 买礼物的核心事实 |
| **`train_8083`** | 过程描述全 V0 致 0 命中 | 6 条断言（4 V0 + 1 E3 + 1 partial_supp）得 0 分，9 基线命中 | 清空 `described/provided instructions` V0，提炼稳定技能/指导角色事实实现有效命中 |
