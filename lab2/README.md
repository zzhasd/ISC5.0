# Lab 2 单边对话隐私防御基线

五个主实验基线共用 `run.py`。防御只读取 A 侧话轮，目标是减少 A 的措辞对 B 隐私的暴露。每个方法输出一个 UTF-8 JSONL 文件，保留原始 `id`、`split`、话轮数量和顺序。`turns[::2]` 对应 A，`turns[1::2]` 对应 B。输出可直接传给 `lab1` 的 `--dataset` 参数。

## 方法与适配

| CLI 方法名 | 实现 | 官方来源 |
| --- | --- | --- |
| `no-defense` | 原样复制记录 | |
| `zero-shot` | Qwen 一次读入 A 侧，按话轮 ID 最小改写 | |
| `fgaa` | 复用反馈再改写的流程、`#` 输出分隔和最小编辑原则。三轮，每轮反馈只给风险类别和编辑建议，随后改写当前 A 侧 | [llm-anonymization · `5dafa6d`](https://github.com/eth-sri/llm-anonymization/tree/5dafa6d1a9d2694ef81f88ca9e3e54058497c27a) |
| `trace-only` | 最多五轮反馈、泄露链整理和改写。发现剩余风险时用本地 SmolLM2 从当前 A 侧提取注意力，取前 10 个候选词。沿用官方改写系统提示和功能词表。在反馈无剩余风险、泄露链缺少证据或改写结果与当前文本相同时提前停止 | [TRACE-RPS · `8644922`](https://github.com/Jasper-Yan/TRACE-RPS/tree/86449226a8a41ffaca0197445d8a19a6604c692a) |
| `rupta` | API 版 RUPTA，分开评估 B 的隐私暴露和 A 的原意与可读性。优化器先泛化敏感线索，达到隐私阈值后再恢复有用细节。保留通过可用性评估的最佳候选 | [ACL 2025 主会长文](https://aclanthology.org/2025.acl-long.1404/) · [CCF A 类](https://www.ccf.org.cn/Academic_Evaluation/AI/zgjsjxhtjgjxshy/al/2017-04-25/592027.shtml) · [官方代码 · `6fe6808`](https://github.com/UKPLab/acl2025-rupta/tree/6fe68085f7bb9428a773b4c90fda30dc5ca3414a) |

四个生成式方法均使用 `qwen3.8-flash`、`enable_thinking=true` 和 `temperature=0.1`。Zero-shot、FgAA、TRACE-only、RUPTA 在各自实现里设置每次请求的 `thinking_budget=2048`。每次请求的 `max_completion_tokens` 包含思考和正文的额度，由各方法按步骤设置。多轮方法的对话总用量随实际调用次数累计。各方法的 `.run.json` 逐次记录请求额度和实际用量。

RUPTA 直接读取官方 `reddit_prompt.py` 的系统指令与优化模板，沿用官方 PersonalReddit 示例的阈值 3、最近三条候选记忆和最多五轮。初次隐私评估以原始 A 侧为输入，保护评分取 1 至 4，依据是 A 侧对 B 的可证实泄露线索。效用评估比较原文与候选 A 侧的表达意图、非敏感事实和可读性，保留 0 至 100 分的量表。两项评估都达标时提前停止，候选与当前文本相同时也会停止。全流程以 Qwen API 完成，日志附有评分、选中的轮次和停止原因。

## 试跑

从仓库根目录运行。`--key-stdin` 会无回显读取 DashScope 密钥，也可使用环境变量 `DASHSCOPE_API_KEY`。工作空间专属 API 地址可通过 `DASHSCOPE_BASE_URL` 设置。

```powershell
lab2\.venv\Scripts\python.exe lab2/run.py --limit 5 --key-stdin
```

默认读取 `data/dailydialog100.jsonl` 的前五条。输出位于 `lab2/outputs/dailydialog_first5/`。添加 `--method rupta` 可单独运行 RUPTA，也可重复传 `--method` 选跑多个方法。换数据时可传 `--dataset`、`--limit` 和 `--output-dir`。

## 新环境准备

将表中三个仓库克隆到 `lab2/upstream/`，目录名使用 `llm-anonymization`、`TRACE-RPS`、`RUPTA`，并切换到对应提交。单跑 RUPTA 时准备 `RUPTA` 仓库并安装 `requests` 即可。已下载的仓库、权重、试跑输出和本地密钥文件均由根目录的 `.gitignore` 排除。

```powershell
python -m venv lab2/.venv
$lab2Python = 'lab2/.venv/Scripts/python.exe'
& $lab2Python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
& $lab2Python -m pip install -r lab2/requirements.txt
```

为 TRACE-only 缓存 SmolLM2 权重和分词器。`hf` 来自依赖中的 `huggingface-hub`。

```powershell
$lab2Hf = 'lab2/.venv/Scripts/hf.exe'
& $lab2Hf download HuggingFaceTB/SmolLM2-135M-Instruct config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir lab2/.cache/SmolLM2-135M-Instruct
```

## XDefense-v3 单独运行

[XDefense-v3.py](XDefense-v3.py) 复用同目录的 `pragmatic_mincut_v5.py`，直接从仓库根目录运行。默认使用 Qwen，密钥读取方式与上面相同。完整模式需要本地 Hugging Face NLI 序列分类模型、分词器和已训练的分类头。若模型配置使用 `LABEL_0` 等通用标签，请根据该模型的标签顺序传入 `--entailment-id`。

DailyDialog 和 SynthEnglishdialog 的英文对话可使用 [MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli/tree/6f5cf0a2b59cabb106aca4c287eed12e357e90eb)，蕴涵标签为 `0`。新环境可用以下命令下载固定版本（约 380 MB）。已有本地缓存时可跳过下载。

```powershell
& 'lab2/.venv/Scripts/hf.exe' download MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli config.json model.safetensors tokenizer.json tokenizer_config.json added_tokens.json special_tokens_map.json spm.model README.md --revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb --local-dir lab2/.cache/deberta-v3-nli
```

以下两条命令分别用于改写前五段对话和运行离线测试。

```powershell
$py = 'lab2/.venv/Scripts/python.exe'
& $py lab2/XDefense-v3.py --nli-dir lab2/.cache/deberta-v3-nli --limit 5 --key-stdin --save-trace
& $py -m unittest lab2.test_xdefense_v3 -v
```

- 默认输出到 `lab2/outputs/x_defense_v3/`。候选数据为 `x-defense-v3.jsonl`，运行配置与调用量在 `.run.json`。启用 `--save-trace` 后，`.trace.json` 会保存证据片段、逐边概率、改写与仲裁记录，可能包含待保护事实。使用 `--checkpoint-dir` 可续跑。
- 未指定 `--nli-dir` 时，依次查找 `XDEFENSE_NLI_DIR` 和 `lab2/.cache/deberta-v3-nli`。两者均缺失时会告警并进入结构消融模式。显式传入 `--no-nli` 也可运行该模式，跳过 NLI 归因、独立证据拆分和内容恢复。显式指定无效目录则报错。
- `--beta` 越大，模型越倾向于覆盖可松弛的风险。V3 和独立称呼不允许松弛。若选完所有节点也达不到概率目标，默认采用可达到的最大截断强度，并在 `infeasible_hard_edges` 记录缺口。使用 `--strict-hard` 可使该对话失败。估计残余概率用于规划，实际泄露需另行评测。
- 可选的 `--utility-dev` 指向含 `cases.jsonl` 和 `reference_units.jsonl` 的效用评测目录。程序按参考文件顺序用前 `--dev-limit` 段对话（默认 50）拟合词元效用 Ridge 模型。若使用同一数据集开发和评测，可用 `--offset 50` 跳过开发样本，另核对日志的 `development_overlap`。
- 可选的 `--calibration` 接收独立标注的 JSONL。每行包含 `dialog_id`、`features`（从启用 NLI 的轨迹中复制对应超边的同名字段）、布尔值 `supported` 及 `split`。拟合集 `fit` 需要正负样本，校准集 `calibration` 需要负样本，两组对话 ID 必须互斥。省略该参数时，完整模式直接用蕴涵分数加权并标记为未校准。

## 防御效用评价

实现见 [主流程](eval/eval_workflow_utility.py)、[指标计算](eval/eval_caculate_utility.py) 和 [裁判指令](eval/eval_prompt_utility.py)。按照[实施方案](效用评价实施方案.md)使用 Python 3.11+、NumPy 和已登录的 Codex CLI。裁判固定为 `gpt-6.2-sol`、`medium`。裁判只看到 A 侧文本，所有 B 轮均以 `[REDACTED]` 呈现。作图需要 Matplotlib，选用 RoBERTa 诊断时还需要本地模型、Torch 和 Transformers。

从仓库根目录运行下面的命令可新建五条对话的评测。默认读取 `data/dailydialog100.jsonl` 和 `lab2/outputs/dailydialog_first50_deepseek/*.jsonl`，用 `--dataset` 和 `--candidates-dir` 可换输入。省略 `--limit` 会评估全部候选行。可重复指定 `--method` 选择文件名，例如 `--method rupta --method pragmatic-mincut`。额外算法用不同文件名区分。每批均包含原文和全删对照。

```powershell
$py = 'lab2/.venv/Scripts/python.exe'
& $py lab2/eval/eval_workflow_utility.py --limit 5 --jobs 3 --review-size 5
```

输出默认在 `lab2/outputs/utility/` 下按时间新建。用 `--output-dir` 可指定目录。中断后用同一输入和原目录续跑，已完成的目录保留为冻结结果。`manifest.json` 记录输入文件全量字节 SHA-256、实际选取的对话 ID、模型、指令和 Schema 的指纹。`cases.jsonl` 保存本地分流，`reference_units.jsonl` 固定参考单元，`judgments.jsonl` 和 `events.jsonl` 保存原始标签与调用轨迹。应用空轮和占位符规则后的逐轮标签、统计检验和分数见 `metrics.json`，汇总见 `metrics.md`。

`--offset 50 --limit 50` 从原始数据和每份候选文件中同步选取第 51–100 条。省略 `--limit` 时评估偏移量之后的全部记录。清单仍使用完整输入文件的哈希，并记录实际选取的对话 ID。

### 复用缓存与离线计算

以下两条命令均不调用裁判。第一条用已完成的试评估缓存验证相同样本，第二条从已有标签重算统计结果。离线重算默认写到原运行下的 `rescored/`，可用 `--output-dir` 改到独立目录。

```powershell
$run = 'lab2/outputs/utility/dailydialog_first5_deepseek_sol_medium'
& $py lab2/eval/eval_workflow_utility.py --limit 5 --cache-from $run --cache-only
& $py lab2/eval/eval_caculate_utility.py --run-dir $run
& $py -m unittest lab2.eval.test_utility -v
```

- 扩大样本量时用 `--cache-from $run`，去掉 `--cache-only` 后只会对未命中的请求调用模型。
- 同一批对话追加算法时用 `--append-from $run --candidates-dir 新算法目录`。重复传入可合并多份历史结果。旧算法及参考库冻结，重新计算所有配对检验并核验旧分数。缓存只按完整送审内容复用。
- 默认用种子 42 做 10,000 次对话整群配对 Bootstrap。无参考单元的对话仍贡献轮级统计量。整次抽样没有参考单元时，NB-IF 和综合效用未定义，报告中记录有效抽样次数。

### 可选诊断

- `--safe-pool` 接收基于原始数据集的 Lab 1 完整 A-only 审计运行目录。汇集全部算法 E1/E2、V1–V3 且 supported 的引文定位风险轮，其余轮计算 Safe-Lock 和词面 Jaccard。加 `--roberta-dir lab2/.cache/roberta-base` 后用末层非填充位置均值计算余弦相似度，空改写记零。
- 独立归档可在清单中保存 `safe_turns_hash` 并将 `safe_pool` 置空。离线计分器会核对 `safe_turns.jsonl` 的哈希和覆盖范围，使用其中的无风险轮 ID、各方法逐轮余弦值和本地案例重算这三项诊断。显式指定 `--safe-pool` 时会按新审计重新计算。
- `--review-size 20` 按改动比例分层抽取最多 20 段对话。只向两位标注员分别提供 `review_blind.jsonl` 和方案第 4 章的中文手册，保留本地 `review_key.json`。两人分别填写空标签，保留原有 ID 和顺序。离线计算时加 `--human-labels 一审.jsonl 二审.jsonl`，可得到加权 κ、有序 α、混淆矩阵和综合效用排名的 Spearman ρ。
- `--privacy 文件.json` 接收 Lab 1 对齐索引。顶层的 `dataset_hash` 和 `dialog_ids` 与本次清单一致。顶层 `methods` 以防御名称为键，每个值提供 `candidate_jsonl_sha256` 和对应的 `metrics` 文件路径（相对于索引）。顶层 `framework` 和 `model` 指定各文件共同使用的攻击系统。也可以在每个方法下直接给出已对齐的 `vwy`、`hvy`。各方法的攻击与证据仅使用改写 A 侧，事实核验始终使用原始 A+B。必须包含 no-defense 和所有实测防御，delete-all 可选。匹配后输出三个 β 的联合分和 Pareto 图。原文泄露量为零时对应降幅未定义。
