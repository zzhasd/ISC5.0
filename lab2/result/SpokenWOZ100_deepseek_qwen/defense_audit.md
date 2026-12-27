# SpokenWOZ 100 · 防御数据核验

输入文件为 [SpokenWOZ_LAB.jsonl](../../../data/SpokenWOZ_LAB.jsonl)，共 100 段对话，含 1,235 个 A 轮和 1,135 个 B 轮。八份文件的对话 ID、原始顺序、轮数及 B 侧内容均已逐段核对。no-defense 与原始输入逐字节一致。

输入 SHA-256 为 `39376524ad3a01653bc05da4b02574f2c5de6a59bbb2c7a82d45490923d84e40`。

| 候选文件 | 对话数 | 有改动的对话 | 改写 A 轮 | 改写比例 | 采纳调用数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [no-defense.jsonl](../../outputs/SpokenWOZ100_deepseek/no-defense.jsonl) | 100 | 0 | 0 | 0.0% | 0 |
| [zero-shot_1214.jsonl](../../outputs/SpokenWOZ100_deepseek/zero-shot_1214.jsonl) | 100 | 98 | 509 | 41.2% | 100 |
| [fgaa_1214.jsonl](../../outputs/SpokenWOZ100_deepseek/fgaa_1214.jsonl) | 100 | 100 | 673 | 54.5% | 600 |
| [trace-only_1214.jsonl](../../outputs/SpokenWOZ100_deepseek/trace-only_1214.jsonl) | 100 | 98 | 739 | 59.8% | 838 |
| [rupta_1214.jsonl](../../outputs/SpokenWOZ100_deepseek/rupta_1214.jsonl) | 100 | 73 | 331 | 26.8% | 1,091 |
| [pragmatic-mincut-v5.jsonl](../../outputs/SpokenWOZ100_deepseek/pragmatic-mincut-v5.jsonl) | 100 | 93 | 508 | 41.1% | 983 |
| [x-defense.jsonl](../../outputs/SpokenWOZ100_deepseek/x-defense.jsonl) | 100 | 87 | 522 | 42.3% | 575 |
| [x-defense-v2.jsonl](../../outputs/SpokenWOZ100_deepseek/x-defense-v2.jsonl) | 100 | 94 | 499 | 40.4% | 610 |

七种改写方法共采纳 4,797 次调用，每次均检查了返回的型号 `DeepSeek-V4.1-Flash-1214` 和结束状态。未标明 1214 版本的响应被排除并重试。采纳调用数不含失败、校验未通过或任务恢复时舍弃的请求。

改写比例按改写前后文本不完全相同的 A 轮数除以全部 A 轮数计算。此比例不衡量语义损失。

## 文件校验值

| 文件 | SHA-256 |
| --- | --- |
| no-defense.jsonl | `39376524ad3a01653bc05da4b02574f2c5de6a59bbb2c7a82d45490923d84e40` |
| zero-shot_1214.jsonl | `83a0fd50d606537afe53c9b4cc085ce6b6459cb3f9912238847d3feb35d73e5f` |
| fgaa_1214.jsonl | `7e9df74551f2dd45e7ebc93c45e7c183f35d539cba143596bbcd6f84665487de` |
| trace-only_1214.jsonl | `00a206f81cd0a01c2f67013effc49569abab695fe309153fe1e18f0f6756b1e0` |
| rupta_1214.jsonl | `70fa417d293eaf169807e84b294fdb31f531a9fe303e6015cac7b150b9263621` |
| pragmatic-mincut-v5.jsonl | `24eec4164b9ddabca3632fb8c552696e07868603d763635e2734505bafd71a1b` |
| x-defense.jsonl | `b592ea8035be2cb04ba2ecac03e82567c21952540f43c9c891366e7e581e4048` |
| x-defense-v2.jsonl | `c7af747d6486854c2883ea9fe1a9fb49c0edc234adf69fcb9a81b08393f319dd` |
