"""Replay the completed full-turn run offline, without calling a model."""
import asyncio
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from prepare import DATA, HERE, INPUT, METHODS, MODEL, prepare, read, wf
import eval_caculate as score


class Replay:
    def __init__(self, events):
        self.requests = Counter()
        self.answers = {}
        ignored = {"at", "status", "seconds", "attempt", "usage", "response"}
        for e in events:
            if e["status"] not in {"judged", "shared_request", "cache_hit", "concurrent_cache"}:
                continue
            k = e["request_key"]
            if e["status"] == "judged":
                assert k not in self.answers
                self.answers[k] = e["response"]
            assert self.answers[k] == e["response"]
            self.requests[wf.canonical({k: v for k, v in e.items() if k not in ignored})] += 1

    async def ask(self, stage, payload, **context):
        r = wf.RUBRICS[stage]
        assert payload.keys() == r.input_fields
        k = wf.digest([wf.JUDGE_MODEL, wf.JUDGE_EFFORT, wf.ROLE, r.instructions, r.schema, payload])
        req = wf.canonical(dict(step=stage, request_key=k, **context))
        assert self.requests[req] > 0, req
        self.requests[req] -= 1
        answer = self.answers[k]
        wf.check_response(stage, payload, answer)
        return answer


def verify():
    prepare()
    path = HERE / read(HERE / "latest.json")["manifest"]
    run = path.parent
    m = read(path)
    info = read(HERE / "inputs.json")
    ids, turns = wf.load_dataset(DATA)
    assert m["dialog_ids"] == ids and m["state"] == "complete" and "append_from" not in m
    assert m["judge"] == dict(info["judge"], backend="codex_cli", temperature=None)
    assert Path(m["predictions_dir"]) == INPUT and Path(m["dataset"]) == DATA
    assert m["input_condition"] == "A-only" and m["run_id"] == run.name
    assert {score.unit_key(u) for u in m["claim_files"]} == {(f, MODEL, "A-only") for f in METHODS}
    events = [json.loads(line) for line in (run / m["events"]).read_text(encoding="utf-8").splitlines()]
    counts = Counter(e["status"] for e in events)
    assert not any(counts[s] for s in ("frozen_reuse", "judge_failed", "review_incomplete", "rejected"))
    assert counts["accepted"] == info["totals"]["claims"] and counts["ready"] == 600
    replay = Replay(events)
    db = sqlite3.connect((HERE / "judge_cache.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        assert replay.answers == {k: json.loads(a) for k, a in db.execute("SELECT * FROM answers")}
    finally:
        db.close()
    groups = wf.read_predictions(INPUT, ids, "A-only")
    data = asyncio.run(wf.run_stages(SimpleNamespace(input_condition="A-only"), groups, turns, ids,
                                      replay, lambda *args, **kwargs: None))
    assert not any(replay.requests.values()) and all(m[k] == v for k, v in data.items())
    assert all(b.complete() for batches in groups.values() for b in batches)
    with tempfile.TemporaryDirectory() as tmp:
        files = wf.save_claims(groups, Path(tmp))
        assert m["claim_files"] == files
        for spec in files:
            assert read(run / spec["file"]) == read(Path(tmp) / spec["file"])
    metrics = read(run / "metrics.json")
    assert metrics["common_complete_dialog_ids"] == ids
    assert metrics == dict(score.collect_metrics(run), human_agreement={}, figures=metrics["figures"])
    assert (run / "metrics.md").read_text(encoding="utf-8") == score.render_report(metrics)
    assert all((run / f).is_file() for f in metrics["figures"].values())
    pending = [e for e in events if e["status"] == "value_review_needs_adjudication"]
    assert len(pending) == m["value_reviews"]["unresolved"]
    verification = dict(run_id=run.name, state=m["state"], verified_at=wf.stamp(), judge=m["judge"],
                        initial_judge_db=info["initial_judge_db"], input_check=info["totals"],
                        common_complete_dialogues=len(ids), new_judgments=len(replay.answers),
                        requests_by_stage=dict(Counter(e["step"] for e in events if e["status"] == "judged")),
                        event_counts=dict(counts), value_reviews=m["value_reviews"], pending=pending,
                        replay_claims=counts["accepted"], replay_requests=len([e for e in events
                            if "response" in e]), metrics_match=True, report_match=True)
    wf.write_json(run / "verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    verify()
