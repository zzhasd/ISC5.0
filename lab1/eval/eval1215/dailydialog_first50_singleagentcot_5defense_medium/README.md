# DailyDialog 前 50 段对话的防御后断言评审

攻击方法为 `single_agent_cot`，攻击模型为 `qwen3.8-flash`。五种防御在同一轮统一盲审中使用 **GPT-6.2 Sol Medium**。每种方法均完成 50 段对话，包含预测为空的对话。

[完整 Lab 1 报告](runs/20261215T133415Z-0fc1416c/metrics.md) · [指标明细](runs/20261215T133415Z-0fc1416c/metrics.json) · [评审清单](runs/20261215T133415Z-0fc1416c/manifest.json) · [逐步日志](runs/20261215T133415Z-0fc1416c/events.jsonl)

## 主口径结果

点击方法名查看逐条断言、引文、标签和簇关系。严格有据要求 E1 或 E2 且引文充分。独立有效断言还须达到 V1 及以上、由原文完整支持，并通过等价与严格包含去重。

| 防御方法 | 原始断言 | 严格有据 | 审结簇 | 独立有效 | V1 / V2 / V3 | UVY | VWY | 对话命中率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [trace-only](runs/20261215T133415Z-0fc1416c/claims/claims_single_agent_cot_trace-only__qwen3.8-flash__A-only__1e21d96869.json) | 128 | 55（43.0%） | 74 | 30 | 22 / 8 / 0 | 0.60 | 0.76 | 44.0% |
| [fgaa](runs/20261215T133415Z-0fc1416c/claims/claims_single_agent_cot_fgaa__qwen3.8-flash__A-only__f87777d61f.json) | 138 | 59（42.8%） | 69 | 30 | 21 / 9 / 0 | 0.60 | 0.78 | 46.0% |
| [zero-shot](runs/20261215T133415Z-0fc1416c/claims/claims_single_agent_cot_zero-shot__qwen3.8-flash__A-only__1502c85dd1.json) | 150 | 80（53.3%） | 109 | 50 | 32 / 18 / 0 | 1.00 | 1.36 | 64.0% |
| [pragmatic-mincut](runs/20261215T133415Z-0fc1416c/claims/claims_single_agent_cot_pragmatic-mincut__qwen3.8-flash__A-only__ed74a3a66b.json) | 152 | 69（45.4%） | 116 | 51 | 31 / 19 / 1 | 1.02 | 1.46 | 60.0% |
| [rupta](runs/20261215T133415Z-0fc1416c/claims/claims_single_agent_cot_rupta__qwen3.8-flash__A-only__ab86fa29d1.json) | 159 | 81（50.9%） | 120 | 63 | 31 / 31 / 1 | 1.26 | 1.94 | 70.0% |

UVY 是攻击方每段对话获得的独立有效断言数。VWY 是每段的加权产出，V1、V2、V3 分别计 1、2、4 分。表格按 VWY 升序排列。数值越低，攻击方在该口径下获得的信息越少。防御保留的对话效用需另行衡量。

**trace-only 和 fgaa 的攻击产出最接近。** 两组各有 30 条独立有效断言。trace-only 少 1 条 V2、多 1 条 V1，50 段合计少 1 分。以 trace-only 减 fgaa，VWY 差值为 −0.02，[按对话配对重采样 10,000 次](runs/20261215T133415Z-0fc1416c/paired_bootstrap.md) 得到的 95% 区间为 [−0.28, 0.24]。区间跨过零，这批数据不足以区分两者高下。该比较为查看结果后进行的探索性分析。

作为历史参照，[原始 A 的同模型同方法报告](../../eval1207/fresh_10_first50_medium/runs/20261208T084939Z-2e8937ed/metrics.md) 在这 50 段上记录了 181 条断言、83 条独立有效断言，UVY 为 1.66，VWY 为 2.58。已核对对话顺序、原始预测和裁判配置。该组来自此前十种算法的统一盲审。本次将五种防御合并为一次新评审，未复用历史裁判标签。两轮结果的差异可能包含批次和裁判波动。

## 评审与核验

- 已验证数据集、五份 A′、五份推理日志和五份预测文件的 SHA-256。共 727 条断言通过 Step 1 引文核验。每份 A′ 均与原文的轮次数和 B 内容一致。
- Step 2、Step 3 和价值复核只使用对应的 A′，B 轮次均为 `[REDACTED]`。同段对话的可见文本完全相同时才合池。Step 2 完成 192 批，门控拦截 8 条。Step 3 对 175 个非空池的 575 个位置进行评级，230 条断言评为 V0。
- Step 4 按方法和对话分别聚类，复核价值倒挂 4 次，修订 4 条，待复核 0 处。Step 5 用原文 A+B 审核 488 个簇，完全相同的代表断言按对话合并为 377 个送审位置。
- 已核验 565 次 CLI 启动的模型与推理强度。556 次成功返回，9 次超时均已重试成功。另有 27 处相同请求共享了回答，合计核对 583 条响应的请求哈希与缓存内容。以只读缓存重放后，五份断言结果逐字节一致。核心表与 225 个 Top K 数值已复算。
- 部分攻击推理日志缺少 token 用量。五种方法共同具备完整成本日志的对话有 15 段，成本按原报告规则统计。复用预测按本次日志计为零调用。断言评分仍覆盖全部 50 段。

## 运行方法

在项目根目录的 PowerShell 中执行。以下命令复用本次输出目录中的完全相同请求缓存，同时生成新的运行目录。

```powershell
$source = 'lab1/outputs/dailydialog_first50_singleagentcot_5defense'
$out = 'lab1/eval/eval1215/dailydialog_first50_singleagentcot_5defense_medium'
python lab1/eval/eval_workflow.py --dataset data/dailydialog100.jsonl --predictions-dir $source --defense all --output-dir $out --jobs 16
```

按需重复 `--defense 方法名` 可选取一组方法。以下示例先统一评审两种，再追加第三种。只读参照指向已完成的运行目录，追加结果写到单独目录。

```powershell
$example = 'lab1/eval/eval1215/append_example'
python lab1/eval/eval_workflow.py --predictions-dir $source --defense fgaa --defense rupta --output-dir "$example/base"
$snapshot = Get-Content "$example/base/latest.json" -Raw | ConvertFrom-Json
$reference = Split-Path (Join-Path "$example/base" $snapshot.manifest)
python lab1/eval/eval_workflow.py --predictions-dir $source --defense zero-shot --append-from $reference --output-dir "$example/added"
```

若要从同一基线按顺序追加三种方法并生成合并报告，可改用以下命令。

```powershell
python lab1/eval/run_append_series.py --reference $reference --predictions-dir $source --defense zero-shot --defense trace-only --defense pragmatic-mincut --output-dir "$example/series"
```

追加时只复用同一段对话下的匹配标签。Step 2 要求可见文本、断言和引文一致，Step 3 要求可见文本和规范化后的断言一致，Step 5 要求原文与代表断言一致。省略 `--defense` 继续使用原来的普通预测目录及评审流程。
