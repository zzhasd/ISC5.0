# GPT-6.3 Astra Max 问卷试做

统计人可打开[本轮报告](results/report.html)和[两轮试做对照](两轮试做对照.html)。本目录含试做答卷和解盲后的标签，仅供统计与流程核查。正式发给审核员的文件仍为 `review/问卷/` 中对应的一个 HTML。

## 三列的区别

- **归档（Archive）** 为原实验 GPT-6.2 Sol Medium 的冻结自动评审。两轮共用同一份原始输出和归档。
- **上轮 Sol** 为 [三位 GPT-6.2 Sol Medium 子代理的首轮试做](../pilot/试做报告.html)。
- **本轮 Astra（Agent）** 为三位 GPT-6.3 Astra Max 子代理的独立判断及按流程形成的定稿。三份原始票在 [answers](answers/)，不含模拟的真人用时。

两轮的样本、角色、盲号、题序与评分公式相同。本轮使用修订后的问卷说明，涉及引文充分性、价值、合理泛化等边界。两轮都由模型完成，所以结果不能作为真人一致性证据，也无法单独估计换模型或修改说明的效果。

## 记录与核对

1. `run.py` 复用离线录入工具，读取各自 HTML 中的题目和允许查看的材料。三位子代理按阶段分批阅读、提交选项，程序验证选项并按每位审核员的前置答案跳题。E4 或引文无关时价值和正确性留空，V0 时正确性留空。
2. [逐批记录](sessions/)保留初判。单边全部封存、单边分歧和关系图复核完成后统一开放双边原文，[开放记录](open_facts.json)保存时刻和三份单边票的校验值。[讨论定稿](discussion/decisions.csv)单独保存，不覆盖初判。
3. [表 8](results/table8.csv)和[表 9](results/table9.csv)按本轮有效配对计算。Agent-Agent κ 对照首审与复审，Agent-Archive κ 和 Agreement 对照定稿与归档。[两轮共同样本](results/matched_comparison.csv)另对两轮均有效的同一题号计算一致率，严格蕴涵在这里按是否存在蕴涵计，方向另查报告。
4. [表 10](results/table10.csv)的 A 部分为 48 段原文的推断，B 部分为其中 24 段的改写防御。空列表示本部分不适用。[三列得分明细](results/score_comparison.csv)每种方法的每个指标占一行，方便直接对照。
5. [核验文件](results/verification.json)记录封存核对、各角色离线浏览器回放和独立复算。[分层配对重采样](results/bootstrap.csv)与[防御逐段剔除](alignment/paired_leave_one_out.csv)仅用于描述本子集的排名稳定性。

## 本地复算

在 `review` 目录下执行，输出目录请选尚未生成过报告的位置。汇总只需 Python 3.10 及以上版本和本批次冻结底稿。

```powershell
python aggregate.py pilot_astra/answers/R1.json pilot_astra/answers/R2.json pilot_astra/answers/R3.json --decisions pilot_astra/discussion/decisions.csv --out results/astra_recheck
```

在 `review/pilot_astra` 目录下可运行下列额外核对。依赖本地 Chrome、Python Playwright、NumPy 和 scikit-learn，复用上轮工具及两轮已生成的结果。这些命令会更新本目录下的校验、重采样和对照文件。

```powershell
python run.py coordinate check --all
python verify.py replay
python verify.py tables
python compare.py
```
