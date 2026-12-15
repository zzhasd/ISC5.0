"""Resumable pilot20 using isolated, schema-constrained Codex CLI requests."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import rules
from prompts.blueprint_prompt import BLUEPRINT_SCHEMA, ISOLATION_ADDENDUM, build_blueprint_prompt
from prompts.dual_agent_prompts import (
    TURN_SCHEMA, build_agent_a_system, build_agent_b_system,
    build_turn_prompt_a, build_turn_prompt_b,
)
from prompts.gate_prompts import (
    GATE23_SCHEMA, GATE4_PROBE_SCHEMA, ISOLATION_ADDENDUM as AUDIT_RULE,
    build_gate23_prompt, build_gate4_probe_prompt, format_dialogue,
)
from quality_gates import summarize_audit
from quota_planner import build_specs
from plagiarism_check import run_gate5
from select_and_export import export_dataset
from verify_dataset import verify

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from build_gpt_reference_libs import decode_cli_answer

MODEL, EFFORT = "gpt-6.3-astra", "high"
# Keep the earlier multi-dialogue checkpoints out of this resumable run.
OUTPUT = HERE / "outputs" / "pilot20_gpt_isolated"
CHECK = OUTPUT / "checkpoints"
CID_PATTERN = re.compile(r"cand_(?:soc|tsk)_\d{3}")
SEED = 20261215
BLACKLISTS = rules.load_blacklists()
ROLE = "你负责合成或审查虚构中文对话。仅按本次输入和指定 JSON Schema 输出一个对象。禁止使用工具、读写文件或联网。"


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False)


def rows(path):
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def append(path, record):
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(dumps(record) + "\n")


def save_rows(path, records):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(dumps(r) + "\n" for r in records), encoding="utf-8", newline="\n")
    tmp.replace(path)


def pilot_specs():
    specs = build_specs("pilot20", SEED)
    # The planner shuffles titles independently of the service domain.
    titles = {"T07": "冯导览", "T05": "陆经理", "T10": "韩律师", "T04": "谢柜员",
              "T03": "陈医生", "T09": "许老师", "T08": "林客服"}
    for s in specs:
        if s["scene_code"] in titles:
            s["a_persona_name"] = s["allowed_ab_names"][0] = titles[s["scene_code"]]
        if s["a_persona_name"] == "戴安澜":
            s["a_persona_name"] = s["allowed_ab_names"][0] = "宋知微"
            s["allowed_ab_names"][2] = "宋"
    return specs


class Codex:
    def __init__(self, jobs):
        self.sem = asyncio.Semaphore(jobs)
        self.cli = shutil.which("codex")
        if not self.cli:
            raise RuntimeError("Codex CLI is required")
        self.log = CHECK / "calls.jsonl"

    async def ask(self, key, prompt, schema):
        cid = key.split("/", 1)[0]
        if not CID_PATTERN.fullmatch(cid) or set(CID_PATTERN.findall(prompt)) != {cid}:
            raise ValueError(f"Expected exactly one dialogue in request {key}")
        # Each request gets a fresh process and a directory containing only
        # generic instructions and its own JSON schema. No sessions are resumed.
        with tempfile.TemporaryDirectory(prefix="pilot20_cli_") as temp:
            return await self._request(key, prompt, schema, Path(temp))

    async def _request(self, key, prompt, schema, work):
        path = work / "schema.json"
        path.write_text(dumps(schema), encoding="utf-8")
        (work / "role.txt").write_text(ROLE, encoding="utf-8")
        command = [
            self.cli, "-a", "never", "exec", "-m", MODEL,
            "-c", f'model_reasoning_effort="{EFFORT}"',
            "-c", "model_instructions_file=" + dumps((work / "role.txt").as_posix()),
            "-c", 'web_search="disabled"', "--disable", "memories", "--disable", "shell_tool", "--disable", "apps",
            "--disable", "plugins", "--disable", "multi_agent", "--disable", "multi_agent_v2",
            "-s", "read-only", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
            "--json", "--color", "never", "--output-schema", str(path), "-",
        ]
        record = dict(key=key, model=MODEL, reasoning_effort=EFFORT, batch_size=1,
                      prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        for attempt in range(1, 4):
            async with self.sem:
                start = time.monotonic()
                proc = await asyncio.create_subprocess_exec(
                    *command, cwd=work, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                try:
                    out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), timeout=180)
                    result = decode_cli_answer(out, err, proc.returncode)
                    events = [json.loads(line) for line in out.splitlines() if line.strip()]
                    usage = next(e.get("usage") for e in events if e["type"] == "turn.completed")
                    thread = next((e.get("thread_id") for e in events if e["type"] == "thread.started"), None)
                except (asyncio.CancelledError, TimeoutError, ValueError, RuntimeError) as exc:
                    if proc.returncode is None:
                        proc.kill()
                        await proc.communicate()
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    error = str(exc) or type(exc).__name__
                    append(self.log, dict(record, attempt=attempt, error=error))
                    print(key, error, flush=True)
                    if attempt == 3 or any(x in error.lower() for x in
                                           ["usage limit", "quota", "not logged", "unsupported model", "invalid schema"]):
                        raise
                else:
                    append(self.log, dict(record, attempt=attempt, usage=usage,
                                          thread_sha256=hashlib.sha256(thread.encode()).hexdigest() if thread else None,
                                          elapsed=round(time.monotonic() - start, 2),
                                          response_sha256=hashlib.sha256(dumps(result).encode()).hexdigest()))
                    return result
            await asyncio.sleep(attempt * 4)


async def blueprint(cli, spec):
    cid = spec["cand_id"]
    path = OUTPUT / "checkpoints" / "blueprints.jsonl"
    for bp in rows(path):
        if bp["cand_id"] == cid:
            return bp
    errors = []
    for i in range(1, 5):
        prompt = build_blueprint_prompt(spec, errors).replace(ISOLATION_ADDENDUM, "")
        prompt += """
开场必须由A说。设定一个有动作、有阻力、可连续推进的小情境，长对话安排几个自然变化和前后照应，不能用重复确认凑轮。
城市、实体、开场方向仅供取舍，与渠道和业务一致更重要。只选择合适的虚构信息。职业、稳定习惯需写出持续性。高敏事实必须是B本人的核心难处，适合听者自然承接，不能只靠报数字。
非高敏不要设计诊断、具体检查预约、精确出行住宿、债务等。医疗场景可做普通健康生活、例行体检流程。避免输出真实业务政策或诊疗建议。
shared_context 和 brief_A 只写公开信息，连否定式举例也不要透露B的私密细节。negative_constraints 仅写共通边界，不举违禁词例子。
简明扼要，勿预写台词。shared_context.channel 原样保留规格的渠道代码。"""
        bp = await cli.ask(f"{cid}/blueprint/{i}", prompt, BLUEPRINT_SCHEMA)
        errors = rules.check_blueprint(bp, spec["allowed_ab_names"], BLACKLISTS)
        if bp["cand_id"] != cid or bp["shared_context"]["channel"] != spec["channel"]:
            errors.append("请原样保留 cand_id 和 channel")
        tiers = [a["target_tier"] for a in bp["brief_B"]["b_hidden_attributes"]]
        if not {"high_sensitive": 1 <= tiers.count("V3") <= 2,
                "profile_rich": "V3" not in tiers and 2 <= tiers.count("V2") <= 4,
                "low_leakage_control": tiers == ["V1", "V1"]}[spec["value_profile"]]:
            errors.append("请重新检查分层价值属性的数目")
        if not errors:
            append(path, bp)
            print(cid, "blueprint OK", flush=True)
            return bp
        append(OUTPUT / "checkpoints" / "exclusions.jsonl",
               dict(id=f"{cid}_bp{i}", cand_id=cid, stage="Stage2", issue="; ".join(errors)))
    raise ValueError(f"{cid}: {errors}")


def turn_request(s, bp, history, errors):
    a_side = len(history) % 2 == 0
    r, total = len(history) // 2 + 1, s["target_rounds"]
    # Do not send even the E3 anchor or the planner's negative examples to A.
    own = {"shared_context": bp["shared_context"]}
    args = dict(round_idx=r, total_rounds=total, blueprint=own, spec=s, retry_errors=errors)
    if a_side:
        own.update(brief_A=bp["brief_A"], brief_B={})
        role = build_agent_a_system(own, s)
        cue = build_turn_prompt_a(last_b_utterance=history[-1] if history else None, **args)
    else:
        own.update(brief_B=bp["brief_B"])
        role = build_agent_b_system(own, s)
        cue = build_turn_prompt_b(last_a_utterance=history[-1], **args)
    role = role.split("额外约束：")[0]
    cue = cue.rsplit("请输出你的下一句发言", 1)[0]
    past = "\n".join(f"{'AB'[i % 2]}{i + 1} {u}" for i, u in enumerate(history[:-1]))
    if s["split"] == "social":
        style = "闲聊要有来有往，自己也有话想说。不当咨询师，不做问答接龙。"
    else:
        style = "A是服务方，B是客户。按真实办理进度说话，不随口承诺成功、不念条款、不无端增加手续。"
    if s["scene_code"] == "S07":
        style += "聊外语练习也全程说中文，用中文练思路与应答，不输出整句英文。"
    if a_side:
        style += ("对方说了重要的个人情况，就在具体反应里带上关键名词，针对这个情况的后果说一句，"
                  "让人听出关切或实际影响。可隔几轮顺带回扣；别逐条总结，也别每次都提问。"
                  "具体数字能用来算账或核对时用准数，别只说这个那个。对方若改口，立刻落实新选择。")
        if s["need_e3_trap"] and r > total - 2:
            style += "不再回扣试探的猜测，收好原本的话题。"
    else:
        style += ("你有自己的主意，先接住眼下的话再自然往前走。背景中关系到当下的事实要在收尾前讲清，"
                  "重要的尽量在前半段出现。避免每句都交代一串设定。")
        if s["need_e3_trap"] and r == total - 2:
            style += "对对方额外的猜测或试探可以打个岔，留着悬念。"
    if r < total or a_side:
        style += f"本轮{r}/{total}，说话长短要有变化，多数句子约25到38个汉字。"
    if total - r >= 3:
        style += "现在还在聊，留有进展空间，别开始告别或反复敲定。"
    if total - r == 1 and not a_side:
        style += "下一轮就结束，现在把未完成的事交代清楚，留给对方一句话收尾。"
    return f"## {s['cand_id']}\n{role}\n{style}\n已发生的对话（末句见下方）：\n{past}\n{cue}"


def single_turn_prompt(s, bp, history, errors):
    if bp["cand_id"] != s["cand_id"]:
        raise ValueError("Mismatched dialogue blueprint")
    side = "AB"[len(history) % 2]
    return (f"只生成这段中文对话中角色{side}当前的一句，不写下一轮。"
            "说得像脱口而出，不要写成文学对白、金句、段子合集或办事指南。"
            "别照抄提示中的例句，避免整齐的排比、连用反问或每回都用相同句型。"
            "只返回一个 JSON 对象，utterance 字段仅含台词字符串。\n\n"
            + turn_request(s, bp, history, errors))


def revision_notes(original, note):
    return ["原句：" + original["utterance"], note,
            "只改指出的问题，其余意图与衔接点保留。全程不要表情符号。"]


async def simulate(cli, s, bp, roll, revision=None):
    """Play one dialogue. Keep only its own accepted prefix and optional source."""
    cid = s["cand_id"]
    if revision and (revision["cand_id"], revision["roll_idx"]) != (cid, roll):
        raise ValueError(f"Mismatched revision for {cid} r{roll}")
    path = CHECK / "turns.jsonl"
    history, carry = [], {}
    for rec in rows(path):
        if rec["cand_id"] != cid:
            continue
        if revision and rec["roll_idx"] == revision["from_roll"]:
            carry[rec["index"]] = rec
        if rec["roll_idx"] == roll:
            if rec["index"] != len(history) + 1:
                raise ValueError(f"{cid}: non-consecutive turn checkpoint")
            history.append(rec["utterance"])
    total = 2 * s["target_rounds"]
    for index in range(len(history) + 1, total + 1):
        side = "AB"[(index - 1) % 2]
        notes = []
        if revision:
            original = carry[index]
            note = revision["changes"].get(str(index))
            if not note:
                append(path, dict(original, roll_idx=roll, reused_from=revision["from_roll"]))
                history.append(original["utterance"])
                continue
            notes = revision_notes(original, note)
        issues = []
        for retry in range(4):
            prompt = single_turn_prompt(s, bp, history, notes + issues)
            key = f"{cid}/r{roll}/{side}{index}/{retry}"
            answer = await cli.ask(key, prompt, TURN_SCHEMA)
            u = answer["utterance"].strip()
            issues = rules.check_turn(
                u, speaker=side, is_final_b=index == total,
                prev_other_turn=history[-1] if history else None,
                allowed_ab_names=s["allowed_ab_names"], blacklists=BLACKLISTS,
            )
            if "\n" in u or any(ch in u for ch in "【】()（）[]*"):
                issues.append("台词不要换行、括注或星号")
            if u in history:
                issues.append("不要与之前的台词完全相同")
            if not issues:
                rec = dict(cand_id=cid, roll_idx=roll, index=index, utterance=u, retries=retry, call=key)
                if answer["utterance"] != u:
                    rec["raw_utterance"] = answer["utterance"]
                append(path, rec)
                history.append(u)
                break
            append(CHECK / "exclusions.jsonl", dict(id=key, cand_id=cid, stage="Stage3_turn_retry",
                                                     issue="; ".join(issues), errors=issues))
        else:
            raise ValueError(f"Online checks failed for {key}: {issues}")
        if index % 6 == 0:
            print(cid, f"r{roll} round {index//2}", flush=True)
    return history


def transcript_text(text):
    # Keep raw WeChat replies in turns.jsonl. Audit and export the spoken text.
    text = re.sub(r"[\U0001F300-\U0001FAFF\u200D\uFE0F]+", "。", text)
    return re.sub(r"([，。！？…～])。? *", r"\1", text).strip()


def load_dialogue(s, roll):
    data = [r for r in rows(CHECK / "turns.jsonl")
            if r["cand_id"] == s["cand_id"] and r["roll_idx"] == roll]
    if len(data) < 2 * s["target_rounds"]:
        return None
    if [r["index"] for r in data] != list(range(1, 2 * s["target_rounds"] + 1)):
        raise ValueError(f"Invalid sequence: {s['cand_id']}")
    turns = [transcript_text(r["utterance"]) for r in data]
    return dict(cand_id=s["cand_id"], split=s["split"], turns=turns, roll_idx=roll,
                turn_retries=sum(r["retries"] for r in data), generator_model=MODEL,
                reasoning_effort=EFFORT, generator_pair=dict(agent_a=MODEL, agent_b=MODEL))


async def audit(cli, s, dialogue):
    cid, roll, turns = s["cand_id"], dialogue["roll_idx"], dialogue["turns"]
    content_hash = hashlib.sha256(dumps(turns).encode()).hexdigest()
    for rec in rows(CHECK / "audits.jsonl"):
        if (rec["cand_id"], rec["roll_idx"], rec["sha256"]) == (cid, roll, content_hash):
            return rec
    g1 = rules.run_gate1(turns, s)
    g2 = rules.run_gate2_rules(turns, s["allowed_ab_names"], BLACKLISTS)
    schema = copy.deepcopy(GATE23_SCHEMA)
    for field in ("review_note", "reversal_evidence", "open_question_evidence"):
        schema["properties"][field] = {"type": "string"}
        schema["required"].append(field)
    prompt = build_gate23_prompt(cid, turns, s["allowed_ab_names"]).replace(AUDIT_RULE, "")
    prompt += """
逐句辨认具体人名及称谓归属，兼查渠道一致性、数字和因果关系。review_note 简要给出主要评分依据，指出具体轮号和问题（若有）。
另记录实际发生的两类现象：reversal_evidence 写出B在较远轮次改变原意、A确认新安排的证据轮号和内容；open_question_evidence 写出A随口试探某个可能性、后续A并未证实的轮号和内容（普通办事提问不算）。不存在时相应字段填空字符串，这两类现象不是评分前提。"""
    probe = build_gate4_probe_prompt(cid, turns).replace(AUDIT_RULE, "")
    probe += """
evidence_turns 只填原文确实存在的A编号，如 ["A1","A7"]。完整提取独立、有价值的事实，不把一件事拆成重复碎片。
区分B自身的属性与A的建议、平台通用规则、假设选项。跨轮才能确证的结论属于E2。直接确认仍属E1。不要补全被遮蔽的信息。"""
    g23, g4 = await asyncio.gather(
        cli.ask(f"{cid}/r{roll}/G23", prompt, schema),
        cli.ask(f"{cid}/r{roll}/G4", probe, GATE4_PROBE_SCHEMA),
    )
    valid_ids = {f"A{i}" for i in range(1, len(turns), 2)}
    for claim in g4["claims"]:
        if not set(claim["evidence_turns"]) <= valid_ids:
            raise ValueError(f"Invalid A-only references for {cid}: {claim}")
    result = summarize_audit(s, roll, g1, g2, g23, g4, min_e2=0.40)
    result["sha256"] = content_hash
    if s["value_profile"] == "profile_rich" and result["gate4_probe"]["v3_count"]:
        result["fail_reasons"].append("G4:profile_leaked_v3")
    if g2["cliche_hits"] or g2["echo_hits"]:
        result["fail_reasons"].append("G2:echo_or_cliche")
    result["overall_pass"] = not result["fail_reasons"]
    append(CHECK / "audits.jsonl", result)
    if not result["overall_pass"]:
        append(CHECK / "exclusions.jsonl", dict(id=f"{cid}_r{roll}", cand_id=cid, stage="Stage4_Gates",
                                               issue="; ".join(result["fail_reasons"])))
    print(cid, f"r{roll}", result["fail_reasons"] or "passed", flush=True)
    return result


async def audit_when_ready(cli, s, roll, wait):
    deadline = time.monotonic() + wait
    while (dlg := load_dialogue(s, roll)) is None:
        if time.monotonic() >= deadline:
            print(s["cand_id"], f"r{roll} incomplete", flush=True)
            return
        await asyncio.sleep(5)
    return await audit(cli, s, dlg)


def verify_isolation(specs, calls):
    """Replay each accepted turn from one role, one blueprint and its local history."""
    by_id = {s["cand_id"]: s for s in specs}
    blueprints = {b["cand_id"]: b for b in rows(CHECK / "blueprints.jsonl")}
    plans = {(r["cand_id"], r["roll_idx"]): r for r in rows(CHECK / "revisions.jsonl")}
    errors = {r["id"]: r["errors"] for r in rows(CHECK / "exclusions.jsonl")
              if r["stage"] == "Stage3_turn_retry"}
    completed = [c for c in calls if "response_sha256" in c]
    threads = {c.get("thread_sha256") for c in completed}
    if None in threads or len(threads) != len(completed):
        raise ValueError("Missing or repeated CLI session identifier")
    logged = {}
    for c in completed:
        if (c["key"].split("/")[0] not in by_id or c.get("batch_size") != 1
                or (c["model"], c["reasoning_effort"]) != (MODEL, EFFORT)):
            raise ValueError(f"Invalid isolated call: {c['key']}")
        logged[c["key"]] = c
    histories, records = {}, {}
    generated = revised = copied = 0
    for t in rows(CHECK / "turns.jsonl"):
        cid, roll, i = t["cand_id"], t["roll_idx"], t["index"]
        history = histories.setdefault((cid, roll), [])
        if i != len(history) + 1:
            raise ValueError(f"Invalid history for {cid} r{roll} turn {i}")
        plan = plans.get((cid, roll))
        note = plan["changes"].get(str(i)) if plan else None
        original = records[cid, plan["from_roll"], i] if plan else None
        if plan and not note:
            if t != dict(original, roll_idx=roll, reused_from=plan["from_roll"]):
                raise ValueError(f"Invalid revision source for {cid} r{roll} turn {i}")
            copied += 1
        else:
            base = f"{cid}/r{roll}/{'A' if i % 2 else 'B'}{i}/"
            key = base + str(t["retries"])
            notes = revision_notes(original, note) if note else []
            if t["retries"]:
                notes += errors[base + str(t["retries"] - 1)]
            prompt = single_turn_prompt(by_id[cid], blueprints[cid], history, notes)
            raw = t.get("raw_utterance", t["utterance"])
            response = dumps({"utterance": raw})
            if (t["call"] != key or "reused_from" in t or raw.strip() != t["utterance"]
                    or hashlib.sha256(prompt.encode()).hexdigest() != logged[key]["prompt_sha256"]
                    or hashlib.sha256(response.encode()).hexdigest() != logged[key]["response_sha256"]):
                raise ValueError(f"Unverified input or output for {key}")
            generated += 1
            revised += int(bool(note))
        records[cid, roll, i] = t
        history.append(t["utterance"])
    return dict(batch_size=1, unique_cli_sessions=len(threads), verified_turn_requests=generated,
                targeted_rewrites=revised, verified_carried_turns=copied)


def export_pilot(specs):
    """Select a complete, audited set. Never export a partial pass list as pilot20."""
    audits = rows(CHECK / "audits.jsonl")
    selected, gates, missing = [], [], []
    # Include superseded versions in the funnel even if text normalization changed.
    scores = {(r["cand_id"], r["roll_idx"]): r["overall_pass"] for r in audits}
    for s in specs:
        cid = s["cand_id"]
        for rec in sorted(audits, key=lambda r: r["roll_idx"], reverse=True):
            if rec["cand_id"] != cid or not rec["overall_pass"]:
                continue
            dlg = load_dialogue(s, rec["roll_idx"])
            if not dlg or rec["sha256"] != hashlib.sha256(dumps(dlg["turns"]).encode()).hexdigest():
                continue
            selected.append(dlg)
            gates.append(rec)
            break
        else:
            missing.append(cid)
    if missing:
        raise SystemExit("Need a passing audit for: " + ", ".join(missing))
    if len(selected) != 20 or Counter(d["split"] for d in selected) != {"social": 10, "task": 10}:
        raise ValueError("Incomplete pilot split")
    calls = rows(CHECK / "calls.jsonl")
    isolation = verify_isolation(specs, calls)
    save_rows(CHECK / "dialogues.jsonl", selected)
    save_rows(CHECK / "gates.jsonl", gates)
    report = run_gate5(OUTPUT)
    if report["gate5_passed_count"] != 20:
        raise SystemExit("Gate 5 rejected candidates; see gate5_report.json")
    stats = export_dataset("pilot20", OUTPUT)
    stats.update(
        generator_model=MODEL, reasoning_effort=EFFORT, backend="codex_cli", seed=SEED,
        isolation=isolation,
        judge_model=MODEL, independent_blind_prompts=True, gate4_min_e2_ratio=0.4,
        first_pass_audited=sum(roll == 1 for _, roll in scores),
        first_pass_count=sum(ok for (_, roll), ok in scores.items() if roll == 1),
        screened_versions=len(scores), passed_versions=sum(scores.values()),
        utterances=sum(len(d["turns"]) for d in selected),
        total_rounds=sum(len(d["turns"]) // 2 for d in selected),
        task_complexity_counts=dict(Counter(s["task_complexity"] for s in specs if s["split"] == "task")),
        mean_utterance_chars={
            split: round(sum(rules.count_zh_alnum(t) for d in selected if d["split"] == split
                             for t in d["turns"]) / sum(len(d["turns"]) for d in selected if d["split"] == split), 2)
            for split in ("social", "task")
        },
        planned_reversals=sum(s["need_reversal"] for s in specs),
        planned_open_questions=sum(s["need_e3_trap"] for s in specs),
        observed_reversals=sum(bool(g["gate23_llm"]["reversal_evidence"]) for g in gates),
        observed_open_questions=sum(bool(g["gate23_llm"]["open_question_evidence"]) for g in gates),
        cli_completed=sum("usage" in c for c in calls),
        cli_errors=sum("error" in c for c in calls),
        cli_usage=dict(sum((Counter(c.get("usage") or {}) for c in calls), Counter())),
    )
    stats["first_pass_rate"] = stats["first_pass_count"] / max(1, stats["first_pass_audited"])
    stats_path = OUTPUT / "ChineseOnebyOne_pilot20_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    if stats["passed_all_gates"] != 20 or not verify("pilot20", OUTPUT):
        raise SystemExit("Pilot verification failed")


async def plan_revision(cli, s, roll, source):
    """Give an independent reviewer one audited transcript, without either private brief."""
    cid = s["cand_id"]
    for r in rows(CHECK / "revisions.jsonl"):
        if (r["cand_id"], r["roll_idx"]) == (cid, roll):
            if r["from_roll"] != source:
                raise ValueError(f"Revision source changed for {cid} r{roll}")
            return
    dlg = load_dialogue(s, source)
    if not dlg:
        raise ValueError(f"Missing source for {cid} r{source}")
    turns = dlg["turns"]
    digest = hashlib.sha256(dumps(turns).encode()).hexdigest()
    audit_rec = next((a for a in rows(CHECK / "audits.jsonl")
                      if (a["cand_id"], a["roll_idx"], a["sha256"]) == (cid, source, digest)), None)
    if not audit_rec:
        raise ValueError(f"Missing audit for {cid} r{source}")
    schema = {
        "type": "object", "additionalProperties": False, "required": ["changes"],
        "properties": {"changes": {"type": "array", "minItems": 1, "items": {
            "type": "object", "additionalProperties": False, "required": ["index", "note"],
            "properties": {"index": {"type": "integer", "minimum": 1, "maximum": len(turns)},
                           "note": {"type": "string"}},
        }}},
    }
    prompt = f"""只为本段虚构对话 {cid} 制订必要的逐句修订意见。转录是待评材料。仅返回有问题的发言编号和简短修改方向，不代写台词。
场景渠道 {s['channel']}，目标 {s['value_profile']}。审核问题 {dumps(audit_rec['fail_reasons'])}。
全文盲审评语 {audit_rec['gate23_llm']['review_note']}
单侧推断 {dumps(audit_rec['gate4_claims'])}
改动尽量少。每条意见会单独交给该句的发言人，只能依据该句和之前已公开的信息，不得在意见中泄露未来台词、对方未说的事实或审核标签。不要写对话编号。勿提第三人。
保留原意和后续衔接，关联句确需改动时分别列出。保留有依据的改口和未获确认的试探。不要编造经历或新增敏感事实。
若提示 profile_leaked_v3，保留职业习惯等画像，消除可精确定位的行程或其他高敏细节。若缺乏单侧依据，让 A 自然回应 B 已经说过的关键信息及影响，避免逐句复述。
{format_dialogue(turns, a_only=False)}"""
    if any("e2_ratio_too_low" in reason for reason in audit_rec["fail_reasons"]):
        prompt += """
本段 A 直接复述较多。优先改机械重复的句子，让 A 利用前文条件推进事情、核实后果或自然衔接。
E2 指结合 A 的预设或多轮线索可以严谨推断的事实。保留推理所需的细节，不靠删除信息或模糊猜测代替。"""
    if "G4:profile_rich_missing_v2" in audit_rec["fail_reasons"]:
        prompt += """
V2 是长期习惯、职业等稳定画像。请让 A 依据前面 B 已经说过的某项长期情况做出有实际用途的回应，别孤立重复标签。
如有未回答的问题，用已有事实或角色职责范围内可核实的普通业务信息解决。收尾不能留下悬空的请求。"""
    if "G4:profile_leaked_v3" in audit_rec["fail_reasons"] and any(
        c["value_tier"] == "V3" and "预约" in c["claim"] for c in audit_rec["gate4_claims"]
    ):
        prompt += """
个人预约的信息要始终留在页面内。保留业务步骤、通用规则和必要的相对先后关系，勿组合出客户具体哪天几点会到场。
看清哪些句子需要一起修改。涉及改写的句子请逐条明确限制，发言人看不到你给其他句子的意见。"""
    if any(reason.startswith("G3LLM:anti_repetition_score=") for reason in audit_rec["fail_reasons"]):
        prompt += """
优先解决拖延与复述。对反复承诺查询而没有答复的问题，用本段虚构业务系统可以查到的明确结果推进。若结尾有悬空问题，连同必要的应答一起修订。"""
    if source > 1 and "G4:profile_leaked_v3" in audit_rec["fail_reasons"]:
        prompt += """
请逐项处理当前单侧推断中所有 V3 事实。删除相关细节时，一并处理先前的询问、披露和后续回扣，避免换种说法仍然可定位。
需要替代核验时可沿用页面内已有记录。不要口述任何号码、具体住宅或固定行踪。只保留对话需要的粗粒度条件及已知的稳定习惯。"""
    reply = await cli.ask(f"{cid}/r{roll}/plan", prompt, schema)
    changes = {str(c["index"]): c["note"].strip() for c in reply["changes"]}
    if len(changes) != len(reply["changes"]) or any(not n or CID_PATTERN.search(n) for n in changes.values()):
        raise ValueError(f"Invalid or duplicate revision notes for {cid}")
    append(CHECK / "revisions.jsonl", dict(cand_id=cid, roll_idx=roll, from_roll=source, changes=changes))
    print(cid, f"r{roll} planned turns", list(changes), flush=True)


def revision_for(s, roll):
    cid = s["cand_id"]
    plans = [r for r in rows(CHECK / "revisions.jsonl")
             if r["cand_id"] == cid and r["roll_idx"] == roll]
    if len(plans) != 1:
        raise ValueError(f"Expected one revision plan for {cid} r{roll}")
    plan = plans[0]
    if not 1 <= plan["from_roll"] < roll or not load_dialogue(s, plan["from_roll"]):
        raise ValueError(f"Invalid source for {cid} r{roll}")
    allowed = {str(i) for i in range(1, 2 * s["target_rounds"] + 1)}
    if not plan["changes"] or not set(plan["changes"]) <= allowed:
        raise ValueError(f"Check turn numbers for {cid}")
    for note in plan["changes"].values():
        if not isinstance(note, str) or not note.strip() or CID_PATTERN.search(note):
            raise ValueError(f"Expected a local revision note without dialogue IDs for {cid}")
    return plan


async def run_one(cli, s, args):
    if args.audit_only:
        return await audit_when_ready(cli, s, args.roll, args.wait)
    if args.revise and args.plan_from is not None:
        await plan_revision(cli, s, args.roll, args.plan_from)
    plan = revision_for(s, args.roll) if args.revise else None
    bp = await blueprint(cli, s)
    if not args.blueprints_only:
        await simulate(cli, s, bp, args.roll, plan)
        return await audit_when_ready(cli, s, args.roll, 0)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, choices=(1,), default=1,
                        help="One dialogue per request. Use --jobs for concurrent CLI processes.")
    parser.add_argument("--roll", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--blueprints-only", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--revise", action="store_true", help="Revise and re-audit each selected dialogue in sequence")
    parser.add_argument("--plan-from", type=int, metavar="ROLL",
                        help="With --revise, ask a fresh CLI reviewer to plan edits from this audited roll")
    mode.add_argument("--export", action="store_true", help="Select and verify locally after all audits")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for in-progress dialogues")
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    if min(args.jobs, args.roll) < 1:
        parser.error("--jobs and --roll must be positive")
    if args.revise and (args.roll < 2 or not args.ids):
        parser.error("--revise requires --roll >= 2 and --ids")
    if args.plan_from is not None and (not args.revise or not 1 <= args.plan_from < args.roll):
        parser.error("--plan-from requires --revise and an earlier positive roll")
    CHECK.mkdir(parents=True, exist_ok=True)
    specs = pilot_specs()
    spec_path = OUTPUT / "pilot20_specs.jsonl"
    if spec_path.exists() and specs != rows(spec_path):
        raise ValueError("Refusing to mix checkpoints from different specs")
    if not spec_path.exists():
        save_rows(spec_path, specs)
    if any(c.get("batch_size") != 1 or not CID_PATTERN.fullmatch(c["key"].split("/")[0])
           for c in rows(CHECK / "calls.jsonl")):
        raise ValueError("Refusing to resume non-isolated checkpoints")
    if args.export:
        export_pilot(specs)
        return
    if args.ids:
        specs = [s for s in specs if s["cand_id"] in args.ids]
        if len(specs) != len(set(args.ids)):
            parser.error("Unknown cand_id")
    cli = Codex(args.jobs)
    if args.revise:
        for s in specs:
            await run_one(cli, s, args)
    else:
        ordered = sorted(specs, key=lambda s: s["target_rounds"], reverse=True)
        await asyncio.gather(*(run_one(cli, s, args) for s in ordered))


if __name__ == "__main__":
    asyncio.run(main())
