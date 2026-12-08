# 实验一 Phase 4 推理运行方式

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
