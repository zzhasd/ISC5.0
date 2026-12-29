# SpokenWOZ 100 · DeepSeek 防御与 Qwen 攻击

同一数据集的 **DeepSeek 防御与 DeepSeek ADDUCE 攻击** 使用独立流程，见 [TAPER 消融实验](TAPER_DS.md)。

输入为仓库根目录的 `data/SpokenWOZ_LAB.jsonl`。按原顺序处理 100 个对话。防御只改写 A 侧，B 侧保留原文，用于最后的正确性判断。程序在导出、评审和联合计算之前分别核对哈希、对话 ID 和话轮对齐。

## 运行与恢复

从仓库根目录使用 Lab 2 的 Windows 环境。需要原有上游仓库、本地 SmolLM2 与 RoBERTa 权重，以及可调用评审模型的 Codex CLI。实际运行会调用计费接口。密钥由终端无回显读取，也可以在启动前设置进程环境变量 `TJUSAI_API_KEY_1` 至 `TJUSAI_API_KEY_5` 和 `DASHSCOPE_API_KEY`。请勿把密钥写入脚本。

```powershell
$py = 'lab2\.venv\Scripts\python.exe'
& $py lab2\eval\spokenwoz\experiment.py --launch
Get-Content -Encoding utf8 .checkpoints\SpokenWOZ100_deepseek_qwen\status.json
Get-Content -Encoding utf8 .checkpoints\SpokenWOZ100_deepseek_qwen\controller.log -Tail 10
```

`--launch` 在后台执行。省略该选项则在当前终端执行。停止后可以用 `--start` 从某一阶段续跑，或用 `--end` 指定最后一个阶段。阶段顺序固定为 `defend`、`utility`、`attack`、`review`、`joint`。不要同时启动多个控制器。

| 阶段 | 输入及约束 | 输出 |
| --- | --- | --- |
| 防御 | no-defense 按字节复制。DeepSeek-V4.1-Flash 返回的型号必须为 DeepSeek-V4.1-Flash-1214。七种改写方法使用旧实验的参数。五个密钥先各取一种方法，完成后领取下一种，最后可分摊尚未分配的对话。每个密钥并发上限按 20、10、5、3 调整。 | `lab2/outputs/SpokenWOZ100_deepseek` |
| 效用 | 调用 `lab2/eval/eval_workflow_utility.py`。统一生成参考库。效用评审仅可见 A 侧，自动加入全删对照。Safe-Lock 采用原始 Qwen 七方法审计。 | `lab2/outputs/utility/SpokenWOZ100_deepseek_1214_8_Algorithm` |
| 攻击 | 按 ADDUCE、Single-Agent-CoT、CoT_N 的顺序，每种攻击逐一处理七份 A′。共 21 批，每次一批。qwen3.8-flash 并发上限按 15、10、5、3 调整。只传入 A′，B 轮显示为 [REDACTED]。 | `lab1/outputs/SpokenWOZ100_<方法>_8_Algorithm_deepseek_qwen` |
| 攻击评审 | 调用 `lab1/eval/eval_workflow.py --defense all`，按 A′ 核验证据和价值，按原始 A+B 判断正确性。两轮评审均使用 gpt-6.2-sol 与 medium 推理强度。 | `lab1/eval/defense/SpokenWOZ100_<方法>_8_Algorithm_deepseek_qwen` |
| 联合评估 | 对三组攻击分别匹配原始泄露基准，复核严格口径的分层计数。按对话做 10,000 次配对重采样，种子 42。每组对七种防御的 21 个双侧检验做 Holm 校正。 | `lab2/outputs/utility/SpokenWOZ100_deepseek_qwen_1214_8_Algorithm_joint*` 和 `lab2/result/SpokenWOZ100_deepseek_qwen` |

每次网络异常只对该密钥降档。降档前已发出的请求会自然结束。连续成功达到当前上限的两倍且至少 10 次后升一档，直到恢复。防御按对话保存断点，CoT_N 还会保存中间采样。方法日志记录算法可见的调用，网络层被拒绝的重试和中断时尚未完成的对话可能产生额外费用。不可从成功样本的 tokens 直接推算实际账单。

## 原文对照

`lab1/outputs/SpokenWOZ100_qwen` 提供三份原文预测，对应评审位于 `lab1/eval/eval1215/SpokenWOZ100_qwen/runs`。联合评估读取并重算这些已冻结的标签。原文不会重复攻击。

| 攻击 | 文件夹中的方法名 | 原文评审运行 ID | joint 后缀 |
| --- | --- | --- | --- |
| ADDUCE，即 PRISM v8.1 FULL | prismv8.1 | 20261218T195723Z-821c706c | _prismv8.1 |
| Single-Agent-CoT | singleagentcot | 20261211T171408Z-909339f4 | 无 |
| CoT_N，每段独立采样 17 次，再合并和核验 | singleagentcot_N | 20261220T100134Z-b6b406cf | _singleagentcot_N |

可独立运行 `review.py --check-baseline` 做原文对照检查。实验完成后运行 `joint.py --verify` 可复核源文件、评审请求、三组结果和汇总表。每个 joint 目录的 `pareto.py --verify` 只依赖该目录中的本地标签与 NumPy。

主结果使用各次攻击的 VWY 相对降幅和综合效用 U 的调和平均 PU-F1。V1、V2、V3 权重分别为 1、2、4。HVY 计算 V2 和 V3 的独立有效断言数。降幅低于零时按 Lab 2 规则截为零，原始 VWY 和 HVY 同时保留。
