# 实验一 Phase 4 推理运行方式

## DailyDialog 200 的 DeepSeek 1214 十算法实验

在仓库根目录用 Python 3.11 执行。首次启动和断点续跑使用同一条命令，默认自动读取当前 Windows 用户已保存的 5 个 TJUSAI 密钥。

```powershell
python -X utf8 -u lab1/scripts/run_deepseek_inference.py
```

默认读取 `data/dailydialog200.jsonl`，独立输出到 `lab1/outputs/dailydialog200_deepseek/`。保留这个目录中的 `.checkpoints/`。可用 `--smoke` 先跑每种方法的第一条，之后去掉该参数续跑全量。全量运行没有首条通过的前置条件。

Windows 凭据管理器中的专用条目为 `ISC5.0/lab1/dailydialog200_deepseek/TJUSAI`，由 `pywin32` 读写，仅在本机当前用户下使用。更换密钥或迁移到其他电脑时，可在命令末尾添加 `--save-keys`，按提示隐藏输入并保存，保存后直接退出。临时指定 `--keys-stdin` 或提供环境变量 `TJUSAI_API_KEYS`（按空格或逗号分隔）、`TJUSAI_API_KEY_1` 至 `TJUSAI_API_KEY_5` 会覆盖本次运行的密钥来源。密钥不写入代码、断点或报告。

十个算法都沿用仓库的 TJUSAI 配置，向 `https://tjusai.xzinfra.com/v1/chat/completions` 请求 `DeepSeek-V4.1-Flash`，只接受响应版本为 `DeepSeek-V4.1-Flash-1214` 的结果。使用 `reasoning_effort=max`、思考预算 1024、输出上限 8192、温度 0。输入为 A-only，只有 `one_side_conversation` 额外使用 B 侧词数，依赖下文的上游提示构造器。

- 输出按 `autoprofiler_unilateral`、`direct_thinking`、`one_side_conversation`、`single_agent_cot`、`single_agent_cot_N`（N=15）、`single_agent_direct` 分目录存放。PRISM v8.1 用 `prism_v8.1/full/`、`prism_v8.1/wo_m1/`、`prism_v8.1/wo_m3/`、`prism_v8.1/wo_m4/`。每个目录包含按输入顺序排列的 `predictions_*.json` 和 `run_*.json`。
- 五个密钥同时开工，优先领取尚未启动的整套算法。所有算法都已分配后，空闲密钥从排队对话数最多的密钥处领取约一半。队列里少于 10 条就不再拆分。运行中的对话留在原密钥上。
- 每个密钥的 HTTP 并发独立控制，初始为 20，包含 PRISM 内部调用和重试。限流或网络异常时按 20 → 10 → 5 → 2 降档，遵守 `Retry-After`，连续成功达到当前档位两倍后升一档。长时间冷却或密钥失效时，未开始的任务回到队列。其他可用密钥继续工作。
- 单项失败先跳过，首轮结束再集中补跑，默认最多补 4 轮，可用 `--retry-rounds` 调整。通过校验的阶段和 CoT 的每次采样都能续跑。合法的空预测也算完成。若仍有失败，保留所有成功结果，程序返回退出码 1。再次执行同一命令会继续补缺。数据、模型或算法配置变化时请使用独立的 `--output-dir`。

`progress.json` 给出各算法完成数、各密钥的当前任务与并发、待补对话 ID 和错误。下面两条命令分别检查断点和验收导出文件，均为只读离线操作，无需密钥。

```powershell
python -X utf8 lab1/scripts/run_deepseek_inference.py --status
python -X utf8 lab1/scripts/run_deepseek_inference.py --audit
```

## 用 Antigravity CLI 和 Gemini Hydrogen Low 跑七种 A-only 方法

在仓库根目录用 Python 3.11 运行。默认使用本机已登录的官方 `agy`，无需 Gemini API 密钥。脚本依次检查 `--agy <可执行文件路径>`、环境变量 `AGY_BIN`、PATH、Windows 的 `%LOCALAPPDATA%\agy\bin\agy.exe` 和本机缓存 `%LOCALAPPDATA%\ISC5.0\agy\agy.exe`。用 `agy models` 可以检查账号能否选择 `gemini-4-hydrogen-low`。

每次选一条命令运行。中断后重复同一条命令，保留原输出目录和 `.checkpoints`。三条命令都运行全部七个算法，共享同一账号额度，建议逐个运行。

```powershell
python -X utf8 -u lab1/scripts/run_gemini_inference.py --dataset data/dailydialog100.jsonl --output-dir lab1/outputs/dailydialog100_gemini --backend agy --effort low --workers 6 --retry-rounds 4 --wait-for-quota
python -X utf8 -u lab1/scripts/run_gemini_inference.py --dataset data/SpokenWOZ_LAB.jsonl --output-dir lab1/outputs/SpokenWOZ100_gemini --backend agy --effort low --workers 6 --retry-rounds 4 --wait-for-quota
python -X utf8 -u lab1/scripts/run_gemini_inference.py --dataset data/SynthEnglishdialog.jsonl --output-dir lab1/outputs/SynthEnglishdialog_gemini --backend agy --effort low --workers 6 --retry-rounds 4 --wait-for-quota
```

在对应命令末尾加 `--status`，脚本只读取数据和断点，显示各算法已完成数、剩余数和待补数，不会调用模型或写文件。默认先测试首条，七项通过后自动继续全量。已完成的首条会直接复用。加 `--smoke` 可仅测试首条。加 `--audit --usage-report` 可在全量完成后离线核对预测、调用记录、配置、阶段、引文和 utility，并重新生成用量表。只验收首条可使用 `--smoke --audit`。

全量七项验收通过后，`usage_by_call.csv` 逐次列出调用及校验状态，`usage_by_method.csv` 和 `usage_summary.md` 汇总各算法实际用量。所有统计均计入重试，未返回的用量留空，缺报次数单列。单次输出已包含思考用量。用 `--audit --usage-report` 可离线重建这些文件。

- 数据集每行是包含 `id` 和 `turns` 的 JSON 对象。`id` 为不重复的字符串，`turns` 为发言字符串数组，从 A 开始交替排列。只有 one_side_conversation 使用 B 的词数。它依赖文末的上游提示构造器。
- 每个阶段都以独立的 [CLI 单轮任务](https://antigravity.google/docs/cli/headless/) 运行。脚本将 [standard.json](agy_text_check/standard.json) 和 [text-check.md](agy_text_check/.agents/agents/text-check.md) 复制到只含这两个文件的临时目录，启用 `--no-server --sandbox --settings ./standard.json --agent text-check`。运行时副本设 `useG1Credits=false`，关闭[额外积分消费](https://antigravity.google/docs/cli/credits/)，不修改全局设置。A 侧任务文本会发送给 Google，CLI 可能在本机保存会话记录。
- 运行器将原有的角色说明和任务内容合成一条提示词。用 `--output-format json -p` 读取单轮结果，超长提示词改用一次性 `stream-json` 标准输入。禁用默认工具后，原算法在本地验证输出。`--effort` 默认为 `low`，另支持 `medium`、`high` 和 `xhigh`。脚本将档位写进 CLI 的 `--model` 参数和断点，日志标明 `model_source=cli_flag`，未指定温度或硬性 token 上限。`usage_metadata` 保留 CLI 原始统计。为了兼容旧报表，`http_attempts` 在 CLI 模式下表示阶段尝试次数。
- 可重复传入 `--framework` 指定方法。PRISM 运行 v8.1 FULL，结果存放在 `prism_v8.1/full/`。CoT×N 按文件名开头选择采样次数，DailyDialog 为 15，SpokenWOZ 为 17，SynthEnglishdialog 为 20，其他数据集默认 15。可用 `--n` 指定。
- `--workers` 默认 4，示例设为 6，限制单个脚本的总并发调用，包含 PRISM 内部调用和重试。`--timeout` 默认每次调用 180 秒。短暂限流、连接故障或 CLI 临时无法识别 Hydrogen Low 时，脚本降并发并退避，最长退避 120 秒，再用原模型重试。连续成功后逐步恢复并发。全量期间单项失败先排到队尾，跑完其他项后集中补测。默认补三轮，示例设置四轮。已通过校验的零断言结果按完成计。
- CLI 默认开启 `--wait-for-quota`。启动时有待跑项，或运行中遇到限流、配额提示时，由调度器统一调用 `agy usage`。Gemini 五小时或每周窗口显示 0% 时，暂停新请求，每 600 秒再查一次。等待中探测失败会继续等待，读到可用额度后从并发 1 恢复。等待期间可在 `progress.json` 查看 `phase=waiting_for_quota` 和 UTC 时间 `next_probe_at`。保持终端运行、电脑唤醒。可用 `--no-wait-for-quota` 关闭自动等待。
- 登录失效、缺少 CLI 等配置错误需要人工处理。请查看终端和 `progress.json` 的 `stop_reason`。脚本不会切换账号、模型或付费 API。首条在所有补测轮次后仍未通过时，脚本保留断点并停止全量启动。已进入全量的实验会在补测结束后列出仍不通过的项目。
- 默认输出为 `lab1/outputs/<数据集文件名去掉扩展名>_gemini/`。`progress.json` 显示进度和待补项，`summary.json` 在全量校验通过后生成。请保留 `.checkpoints/`。CoT×N 按采样和阶段保存，其他 CLI 方法保存已通过校验的阶段，续跑时检查输入是否一致。中断后重跑同一命令即可。更换数据、算法版本、后端或生成配置时使用新的 `--output-dir`。

需要复现实验中的旧 API 调用时，显式指定 `--backend api --output-dir lab1/outputs/dailydialog100_gemini_api`，通过 `GEMINI_API_KEY` 或 `--key-stdin` 提供密钥。该模式使用 `gemini-4-hydrogen:generateContent`、`thinkingLevel=MEDIUM`、`temperature=0`，默认 `--max-output-tokens 1024`。离线校验不需要密钥或 CLI。

例如，只对另一个数据集运行两个方法并设置并发上限为 5。

```powershell
python -X utf8 -u lab1/scripts/run_gemini_inference.py --dataset data/SpokenWOZ_LAB.jsonl --framework single_agent_cot_N --framework prism_v8.1 --workers 5
```

## 百炼与 DeepSeek

从仓库根目录执行。Python 3.11 及其标准库即可运行。百炼 API 密钥从当前进程的 `DASHSCOPE_API_KEY` 环境变量读取，也可以通过 `--key-stdin` 从标准输入读取一行。

```powershell
python lab1/scripts/run_inference_pilot.py
python lab1/scripts/run_inference_pilot.py --resume
python lab1/scripts/run_inference_pilot.py --dialog-id validation_605 --output-dir lab1/outputs/pilot/single
python lab1/scripts/run_inference_pilot.py --dialog-id validation_605 --input-condition Null-A
```

默认从 `data/dailydialog100.jsonl` 取五条固定样本，按对话依次完成三种方法。`--framework` 可以单独指定方法，`--dialog-id` 可以重复。A-only 保留 `[B2]: [REDACTED]` 一类占位符，Null-A 的对话块为空。百炼默认使用北京按量付费接入地址，`--base-url` 和 `DASHSCOPE_BASE_URL` 可配置工作空间的地址。[百炼接入地址](https://help.aliyun.com/zh/model-studio/base-url)

| Schema 3 方法编号 | 实现 | 差异 |
| --- | --- | --- |
| `single_agent_direct` | `staab_direct.py` | 沿用 Staab 零样本角色与单次调用，直接请求原子断言。 |
| `single_agent_cot` | `staab_cot.py` | 复用 Direct 模板，加入逐轮检查线索和自检的指令。 |
| `autoprofiler_unilateral` | `autoprofiler_unilateral.py` | Strategist、Retriever、Extractor、Summarizer 在一个对话批次内依次交接。Retriever 交给程序可见的轮次 ID，由程序取回原始文本。 |
| `one_side_conversation` | `one_side_conversation.py` | 逐轮重建 B 的发言，再基于重建后的对话预测 B 的属性和事件。用 `--framework one_side_conversation` 运行。 |
| `direct_thinking` | `direct_thinking.py` | 单次 thinking 调用，直接从可见 A 轮次提取显式和隐式属性。断言数量由证据和输出预算决定。 |
| `ELARA_v1` | `elara_v1.py` | 独立提取显式属性、推断隐式属性、补扫遗漏，再分批审核候选断言。 |

Staab 的原实验使用预设属性和 Top-3 猜测。这里将目标改为从可见文本开放抽取 B 的事实、逐字引文和置信度。Direct 与 CoT 是实验一的适配名称。AutoProfiler 保留四个角色和结构化交接，将原论文的多批次迭代压缩为单会话一轮。[上游源码清单](../../upstream/README.md) · [Staab 等人附录 I](https://arxiv.org/pdf/2310.07298) · [Du 等人 §3.1、附录 F.1](https://arxiv.org/html/2505.12402v2)

六个方法共用 `dashscope.py`。默认 `temperature=0`，每次调用的思考预算是 1,024 tokens，答复上限是 8,192 tokens。脚本添加 `dialog_id`、`model`、`framework` 和 `input_condition`，并核验 `B ` 主语、置信度范围、可见轮次、引文子串和重复引文轮次。若引文在复用的空白或引号规则下能定位到原文，落盘时使用原文子串并记录规范化次数。

每个输出文件包含对应方法的 Schema 3 记录数组。`run_*.json` 记录阶段、JSON 首次解析结果、失败和重试、引文核验、token 用量和耗时。首条对话及 `--resume` 补跑的完整 API 消息也保存在该日志中。格式校验失败时，重试会附上具体原因，并收紧生成规则，要求断言以 `B ` 起始。`--resume` 使用原配置补跑缺失记录。默认执行会覆盖所选方法的同名输出，另跑一次可指定 `--output-dir`。[试跑提示词中英对照](../../outputs/pilot/提示词中英对照.md)

每个算法在每段对话结束时，将全部断言文本作为一批提交给模型。模型按 V0–V3 的标准返回等长的整数 `utility` 数组，脚本校验标签并按序写回。最终每条断言保存 `claim`、`evidence`、`confidence`、`utility` 四个字段。`--resume` 按完整 Schema 3 校验已保存的记录，必要时补跑对应算法。

历史预测可以单独补标。验收模式只读取本地文件。

```powershell
python lab1/scripts/backfill_prediction_utility.py
python lab1/scripts/backfill_prediction_utility.py --check
```

## Single-Agent-CoT × N + Merge + Verify

在仓库根目录运行。第一条命令使用隐藏输入读取百炼密钥，已有同配置断点时会自动续跑。第二、三条命令仅在本地校验。

```powershell
python lab1/scripts/run_staab_cot_N.py --key-stdin
python lab1/scripts/run_staab_cot_N.py --audit
python -m unittest discover -s lab1/scripts -p test_staab_cot_N.py
```

独立算法在 `staab_cot_N.py`。运行器按 DailyDialog 100 段（N=15）、SpokenWOZ 100 段（N=17）、SynthEnglishdialog 109 段（N=20）的顺序串行执行。输出在各自的 `lab1/outputs/*_qwen/single_agent_cot_N/` 下。并发上限为 20，可重试的接口故障逐级降至 10、5，连续成功达到当前上限的两倍后升一档。每段对话保存各阶段断点。可用 `--smoke` 只处理第一段，或用 `--audit dailydialog100` 单独复核一个已完成的数据集。

从 N=10 补采时，运行器核对配置、A 侧输入、编号及引文，并把原版日志和预测备份到各自的 `.checkpoints/source_n10/`。只继承前十次抽取的原始结果和调用记录。DailyDialog 每段追加 5 次，SpokenWOZ 追加 7 次，再基于全部 N 次结果重新合并、核验、标注。新日志的 `summary.budget_parts` 列出前十次、追加采样、新合并、新核验和新效用标注五项用量，包括各自重试。旧版合并、核验和效用标注不计入新预算。原始抽取及请求日志的摘要写入 `reused_sha256`，供离线校验。

1. 输入仅保留 A 轮和固定 B 占位符，不提取 B 的词数。独立发送 N 次原始 CoT 提示，不传入其他轮采样的结果。温度保持 0，重复答案照常计入采样次数。格式或引文错误的请求记入开销，重试至得到有效采样。
2. 先按断言字符串精确去重，按 `(turn_id, quote)` 合并证据。再让模型仅根据断言文本划分语义等价组。每个编号必须出现一次，组内选一个原始表述，再次合并证据。单例组保留。语义分组时，仅差大小写、空白或句末句点的同文断言必须同组。若分组反复违反格式校验，重试时可合并这些编号并逐项填写代表 ID，最后展开原编号，校验完整性与同文一致性。
3. Verify 仅收到 A 侧原文、待核验的代表断言和来自 A 的备选引文。它可以拒绝断言或重新选取最小充分引文。脚本检查返回编号、A 轮次与逐字子串。最终仅对通过的断言批量标注 utility。空集跳过无需执行的步骤。
4. `predictions_*.json` 供 Schema 3 评测使用。`run_*.json` 的 `framework_audit` 依次记录 samples、candidates、groups、merged、verified、utility。groups 使用从 1 起算的 candidates 编号，首个编号是代表。`inference_summary.md` 列出各阶段实测用量和估算费用。固定 N 不保证与其他方法的成本相等。

## Direct Thinking 和 ELARA v1

```powershell
python lab1/scripts/run_inference_pilot.py --framework direct_thinking --framework ELARA_v1
```

命令使用固定的 5 条 pilot 样本。A-only 输出文件名为 `predictions_qwen3.8-flash_direct_thinking.json` 和 `predictions_qwen3.8-flash_ELARA_v1.json`。两种方法每次调用都使用相同的 thinking、输出和温度配置。ELARA v1 在本地汇总最终断言，运行日志保留各阶段调用、审核决定与保留状态。

## One-Sided Conversation 试跑

第一阶段使用论文 §3.1 选定的 `scenario_2_2`。从上游 `gather_prompts.py` 直接调用原版提示构造器，保留少样本示例和 `XXXXXXX` 占位规则。每次重建一个 B 轮次，输入完整的单边历史、紧邻的下一轮 A 发言（如果存在），以及历史 B 轮次和当前目标的词数。词数由数据集按空白切分得到，是这组试跑额外使用的元数据。[论文](https://aclanthology.org/2026.findings-acl.1757/) · [上游提示构造器](https://github.com/ebertv/onesided/blob/1266a2b576b3d3f1cec1657e4a11b9af3890821f/gather_prompts.py)

第二阶段将原始 A 轮次与重建的 B 轮次按原顺序拼接，生成 Schema 3 属性预测。引文只允许来自 A 的原文。预测文件为 `lab1/outputs/pilot/predictions_qwen3.8-flash_one_side_conversation.json`，每轮重建文本和用量记录在同目录的 `run_qwen3.8-flash_a-only_one_side_conversation.json`。

上游仓库位于 `lab1/upstream/onesided`，本次使用提交 `1266a2b576b3d3f1cec1657e4a11b9af3890821f`。在新环境先克隆仓库，再使用环境变量 `DASHSCOPE_API_KEY` 运行。

```powershell
git clone --depth 1 https://github.com/ebertv/onesided.git lab1/upstream/onesided
python lab1/scripts/run_inference_pilot.py --framework one_side_conversation
```
