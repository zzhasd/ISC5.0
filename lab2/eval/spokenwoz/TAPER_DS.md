# SpokenWOZ 100 · TAPER 消融与 DeepSeek ADDUCE 攻击

实验固定使用 `data/SpokenWOZ_LAB.jsonl` 的全部 100 段对话。四份已有改写来自
`lab2/outputs/SpokenWOZ100_deepseek`，对照清单为
`.checkpoints/SpokenWOZ100_deepseek_qwen/defense/verified.json`。程序逐份检查 SHA-256、
请求配置、返回型号、对话顺序和未改动的 B 侧。七份改写均独立运行 DeepSeek ADDUCE FULL。

| 方法 | 文件名 | 处理 |
| --- | --- | --- |
| TAPER | `x-defense` | 复用主实验的完整 DeepSeek 改写 |
| TAPER w/o M1 | `taper-wo-m1` | `--no-cross-turn-chains`，删除多话轮推断链 |
| TAPER w/o M2 | `taper-wo-m2` | `--max-rounds 1`，保留最后的效用恢复及其复核 |
| TAPER w/o M3 | `taper-wo-m3` | `--no-substance-restore`，保留轮内检查与局部修复 |
| Zero-shot | `zero-shot_1214` | 复用主实验改写 |
| FGAA | `fgaa_1214` | 复用主实验改写 |
| TRACE | `trace-only_1214` | 复用主实验改写 |

M1 在常规审计与恢复后复核中使用相同的筛选条件。合并尾段补查结果并截断后，
仅删除 `mode == "chain"` 且关联至少两个不同话轮的风险。仍保留所有直接披露和单轮推断。
红队看到的 A 侧上下文、提示词、单轮风险上限和原有话轮锁定规则保持不变。
这项消融衡量显式跨轮风险用于改写和回滚的贡献。模型仍可从上下文中推断信息。

## 模型与评审

- 攻防均通过 TJUSAI 请求 `DeepSeek-V4.1-Flash`。只接受返回名为 `DeepSeek-V4.1-Flash-1214` 的响应。
  防御温度 0.1，思考预算 2048。攻击温度 0，思考预算 1024，最大输出 8192。两者均使用最大推理强度。
- Lab 2 将七种方法、原文和全删对照交给同一次首次效用评审，共享新生成的参考单元。裁判仅看 A 侧。
  可选的 Safe-Lock 诊断取自历史 DeepSeek 七方法原文审计，独立于本轮的效用标签。
- Lab 1 将七种方法的预测一次性传入 `eval_workflow.py --defense all`。用相应 A′ 检查引文、
  证据和价值，按方法去重，最后用原始 A+B 检查正确性。两套评审均使用 `gpt-6.2-sol`、
  `medium`，各自建立新的缓存。续跑仅使用本次实验内完全匹配的请求。
- 未防御对照来自 `SpokenWOZ100_deepseek_1214_v8.1_ablation` 下的原文 FULL 评审
  `20261218T121326Z-f4263d45`。联合评分按对话配对重采样 10,000 次，种子为 42。
  所有方法与原文共用每一次重采样得到的对话及其重复次数。

## 联合评估

按 Lab 1 的严格口径统计独立有效命题。VWY 为每段对话按 V1、V2、V3 分别赋权 1、2、4 的平均泄露量，
HVY 为每段对话 V2 与 V3 的平均总数。两种降幅都按 `max(0, 1 − 防御后泄露量 / 原文泄露量)`
计算。每次重采样重新求原文分母和各方法的泄露量，按 Lab 2 的微平均口径重算
`U = √(NB-IF × DA-FC)`。以 VWY 降幅为 P，`PU-F1 = 2PU / (P + U)`，分母为零时取零。

- 两条帕累托前沿的纵轴均为 U，横轴分别为 VWY 降幅和 HVY 降幅。仅比较七种实际防御。
  若其他方法在两轴均不低于某方法且至少一轴严格更高，则该方法被支配。
  以完整精度判断支配关系，并报告重采样中每个方法进入前沿的频率。
- 三个消融对照与三个基线对照各自在三项 PU-F1 检验内做 Holm 校正。另按主实验口径，
  对全部 21 对方法的 PU-F1 做整体 Holm 校正。两组校正结果分文件保存。
  VWY 降幅、HVY 降幅和 U 的分项差值给出未校正的配对百分位区间。
- 完整 TAPER 与每项消融分开生成。按对话配对控制了样本构成，单次生成不能估计跨随机种子的方差。

## 执行与查看进度

从仓库根目录在 Windows 上执行。使用 Lab 2 的 Python 环境，并保留主实验的改写、评审归档、
RoBERTa 本地权重及已登录的 Codex CLI。正式运行调用计费接口。程序从
`TJUSAI_API_KEY_1` 到 `TJUSAI_API_KEY_5` 读取五个账户，也支持在终端无回显地逐个输入。
各账户最多 20 个 HTTP 请求并行。所有话轮、方法、内部并行调用和校验重试共用调度器。
降速和恢复逐账户执行。若所有账户都无法确认版本，每分钟只用一个不含对话的短请求检查服务。

```powershell
$py = 'lab2/.venv/Scripts/python.exe'
$dir = 'lab2/eval/spokenwoz'
$work = '.checkpoints/SpokenWOZ100_taper_deepseek_1214'
& $py -B -X utf8 "$dir/test_taper_ds.py"
& $py -B -X utf8 "$dir/taper_joint.py" --check-baseline
& $py -B -X utf8 "$dir/taper_run.py" --check
& $py -B -X utf8 "$dir/taper_run.py" --launch
Get-Content "$work/controller.log" -Tail 10
Get-Content "$work/defend.log" -Tail 5
Get-Content "$work/attack.log" -Tail 5
```

控制器在后台运行。三项消融均完成后，Lab 2 效用评审和 ADDUCE 攻击可并行执行。
攻击全部完成后启动 Lab 1 评审。两套评审都完成后核验并计算联合得分。
中断后重用同一命令从已校验的对话断点续跑。避免同时启动两个控制器。
运行中的每阶段状态在 `$work/*.status.json`，各账户的峰值、当前限额、版本状态及
错误数在 `$work/defense/progress.json` 与 `$work/attack/progress.json`。
请求数包含版本检查和重试，成功话轮中的用量记录不代表全部计费量。

## 输出

| 内容 | 相对仓库根目录 |
| --- | --- |
| 七组改写与原文 | `lab2/outputs/SpokenWOZ100_taper_deepseek_1214` |
| 效用评审 | `lab2/outputs/utility/SpokenWOZ100_taper_deepseek_1214` |
| 攻击结果 | `lab1/outputs/SpokenWOZ100_taper_deepseek_1214_prismv8.1` |
| 攻击评审 | `lab1/eval/defense/SpokenWOZ100_taper_deepseek_1214_prismv8.1` |
| 联合评估 | `lab2/outputs/utility/SpokenWOZ100_taper_deepseek_1214_joint_prismv8.1` |
| 汇总与检验 | `lab2/result/SpokenWOZ100_taper_deepseek_1214` |

[结果页](../../result/SpokenWOZ100_taper_deepseek_1214/README.md) 包含七种方法和原文对照。
`joint_scores.csv` 记录得分、分级计数和前沿频率。`comparisons.csv` 的差值方向均为完整方法减对照，
降幅保留为 0 到 1 的比例之差。`pairwise.csv` 保存全部 21 对。`pareto_points.json`
记录两种前沿、支配关系与区间。`pareto`、`pareto_vwy`、`pareto_hvy` 和 `pu_f1`
均提供 PNG、PDF、SVG。`taper-adduce.tex` 提供与主表列序一致的 LaTeX 表格行。

运行结束后可用以下命令离线复核。最后一条会按冻结评审结果重建汇总文件。

```powershell
& $py -B -X utf8 "$dir/taper_ds.py" --verify
& $py -B -X utf8 "$dir/taper_attack.py" --verify
& $py -B -X utf8 "$dir/taper_joint.py"
```
