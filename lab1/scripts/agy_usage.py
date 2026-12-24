"""Reconcile raw Antigravity token counts with the lab's normalized call logs."""

import csv
import io
import statistics
from collections import defaultdict

from build_gpt_reference_libs import write_atomic


FIELDS = ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens")


def usage_rows(method, runs):
    """One row per logged attempt, including failed checks. Missing usage stays blank."""
    for run in runs:
        for index, call in enumerate(run["calls"], 1):
            raw = call.get("usage_metadata") or {}
            usage = call.get("usage") or {}
            numbers = {key: raw.get(key) for key in FIELDS}
            thinking = numbers["thinking_tokens"]
            output = numbers["output_tokens"]
            if any(v is not None and (type(v) is not int or v < 0) for v in numbers.values()):
                raise ValueError(f"{method} {run['dialog_id']}: invalid token count.")
            if (thinking != (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                    or output != usage.get("completion_tokens")
                    or numbers["input_tokens"] != usage.get("prompt_tokens")
                    or numbers["total_tokens"] != usage.get("total_tokens")):
                raise ValueError(f"{method} {run['dialog_id']}: raw and normalized token counts differ.")
            yield dict(framework=method, dialog_id=run["dialog_id"], call_index=index, stage=call["stage"],
                       sample=call.get("sample"), attempt=call["attempt"], accepted=call["accepted"],
                       request_id=call.get("request_id"), model=call.get("provider_model"),
                       thinking_level=call.get("thinking_level"), **numbers,
                       answer_tokens=output - thinking if None not in (output, thinking) else None,
                       agy_seconds=call.get("agy_seconds"))


def totals(rows):
    thoughts = [r["thinking_tokens"] for r in rows if r["thinking_tokens"] is not None]
    return dict(attempts=len(rows), accepted=sum(r["accepted"] for r in rows),
                missing_total=sum(r["total_tokens"] is None for r in rows),
                missing_thinking=len(rows) - len(thoughts),
                **{key: sum(r[key] for r in rows if r[key] is not None) for key in (*FIELDS, "answer_tokens")},
                mean_thinking=round(statistics.mean(thoughts), 2) if thoughts else None,
                max_thinking=max(thoughts, default=None),
                rejected_total_tokens=sum(r["total_tokens"] or 0 for r in rows if not r["accepted"]))


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(path, stream.getvalue())


def export_usage(folder, config, stats, rows):
    """Write reports only after the run passes the full offline audit."""
    by_method = defaultdict(list)
    seen = set()
    for row in rows:
        rid = row["request_id"]
        if rid:
            if rid in seen:
                raise ValueError(f"Repeated agy conversation in usage logs: {rid}")
            seen.add(rid)
        by_method[row["framework"]].append(row)
    summary = []
    for method, result in stats.items():
        count = totals(by_method[method])
        for field, standard in (("attempts", "http_attempts"), ("input_tokens", "prompt_tokens"),
                                ("output_tokens", "completion_tokens"), ("thinking_tokens", "reasoning_tokens")):
            if count[field] != result[standard]:
                raise ValueError(f"{method}: inconsistent usage for {field}")
        summary.append(dict(framework=method, records=result["schema3_records"], claims=result["total_claims"],
                            empty_predictions=result["empty_predictions"], **count))
    summary.append(dict(framework="TOTAL", **{key: sum(r[key] for r in summary)
                                             for key in ("records", "claims", "empty_predictions")}, **totals(rows)))
    write_csv(folder / "usage_by_call.csv", rows)
    write_csv(folder / "usage_by_method.csv", summary)
    lines = [
        f"# {folder.name} · {config.model}", "",
        "每次调用由 agy 返回实际用量。思考档位为 " + config.thinking_level + "，未设置数值上限。"
        "输出包含思考和回答，总量按 CLI 返回值求和。表中包括未通过格式校验的生成。"
        "没有返回用量的尝试在明细中留空，不估算消耗。", "",
        "| 算法 | 记录 | 断言 | 尝试 | 通过 | 缺总量 | 输入 | 输出 | 其中思考 | 思考均值 | 思考峰值 | 总量 |",
        "| --- |" + " ---: |" * 11,
    ]
    for s in summary:
        nums = [s[key] for key in ("records", "claims", "attempts", "accepted", "missing_total", "input_tokens",
                                   "output_tokens", "thinking_tokens", "mean_thinking", "max_thinking", "total_tokens")]
        lines.append("| " + s["framework"] + " | " + " | ".join(f"{v:,}" if v is not None else "—" for v in nums) + " |")
    lines += ["", "[按算法汇总](usage_by_method.csv) · [逐次调用明细](usage_by_call.csv)", ""]
    write_atomic(folder / "usage_summary.md", "\n".join(lines))
