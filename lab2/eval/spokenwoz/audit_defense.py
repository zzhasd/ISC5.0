"""Generate a short, key-free audit of the eight exported candidates."""
from collections import Counter

from common import CANDIDATES, DATA, DIGEST, ROOT, STEMS, WORK, lines, originals, read, sha
from defend import CFG, check_export


def main():
    rows = originals()
    at = sum(len(r["turns"][::2]) for r in rows)
    bt = sum(len(r["turns"][1::2]) for r in rows)
    assert sha(CANDIDATES/"no-defense.jsonl") == DIGEST
    verified = read(WORK/"defense/verified.json")
    assert len(verified["sha256"]) == 19
    assert all(sha(CANDIDATES/f) == v for f,v in verified["sha256"].items())
    summary = ROOT/"lab2/result/SpokenWOZ100_deepseek_qwen"
    summary.mkdir(parents=True,exist_ok=True)
    out = ["# SpokenWOZ 100 · 防御数据核验", "",
           f"输入文件为 [SpokenWOZ_LAB.jsonl](../../../data/{DATA.name})，共 {len(rows)} 段对话，"
           f"含 {at:,} 个 A 轮和 {bt:,} 个 B 轮。八份文件的对话 ID、原始顺序、轮数及 B 侧内容均已逐段核对。"
           "no-defense 与原始输入逐字节一致。", "", f"输入 SHA-256 为 `{DIGEST}`。", "",
           "| 候选文件 | 对话数 | 有改动的对话 | 改写 A 轮 | 改写比例 | 采纳调用数 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    hashes = []
    total = Counter()
    for method,stem in {"no-defense":"no-defense",**STEMS}.items():
        if method in STEMS:
            check_export(method,rows)
        p = CANDIDATES/(stem+".jsonl")
        exported = lines(p)
        changed = [sum(a!=b for a,b in zip(r["turns"][::2],o["turns"][::2],strict=True))
                   for r,o in zip(rows,exported,strict=True)]
        calls = Counter(c["provider_model"] for r in read(p.with_suffix(".run.json"))["dialogues"]
                        for c in r["calls"] if c.get("accepted"))
        total.update(calls)
        out.append(f"| [{p.name}](../../outputs/{CANDIDATES.name}/{p.name}) | {len(exported)} | "
                   f"{sum(n>0 for n in changed)} | {sum(changed)} | {sum(changed)/at:.1%} | {sum(calls.values()):,} |")
        hashes.append(f"| {p.name} | `{sha(p)}` |")
    assert set(total)=={CFG.model}
    out += ["", f"七种改写方法共采纳 {total[CFG.model]:,} 次调用，每次均检查了返回的型号 `{CFG.model}` 和结束状态。"
            "未标明 1214 版本的响应被排除并重试。采纳调用数不含失败、校验未通过或任务恢复时舍弃的请求。", "",
            "改写比例按改写前后文本不完全相同的 A 轮数除以全部 A 轮数计算。此比例不衡量语义损失。", "",
            "## 文件校验值", "", "| 文件 | SHA-256 |", "| --- | --- |", *hashes, ""]
    (summary/"defense_audit.md").write_text("\n".join(out),encoding="utf8")
    print("Verified eight defenses", summary/"defense_audit.md")


if __name__ == "__main__":
    main()
