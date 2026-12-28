"""Cross-check sealed Astra ballots, browser downloads, and the three tables."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

from run import HERE, answer
import coordinate
import aggregate as a


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sessions():
    db = a.load_batch()
    _, _, todo = coordinate.inspect(db, True)
    assert not todo, todo
    release = a.parse_json(HERE/"open_facts.json")
    records = {}
    for role in answer.KEYS:
        path = HERE/"answers"/(role+".json")
        questionnaire = HERE.parent/"问卷"/(role+".html")
        ballot = a.parse_json(path)
        assert ballot["model"] == "gpt-6.3-astra" and ballot["reasoning_effort"] == "max"
        assert ballot["rubric"] == "48-24.r2"
        assert ballot["sealedAt"] == release["sealed"][role]["sealedAt"]
        assert ballot["sealedAt"] <= release["at"] == ballot["lockedAt"] <= ballot["finishedAt"]
        cards = answer.read(role)["cards"]
        session = a.parse_json(HERE/"sessions"/(role+".json"))
        assert sum(b["n"] for b in session["batches"]) == len(session["votes"])
        for batch in session["batches"]:
            first = cards[batch["first"]-1]["stage"]
            assert first == cards[batch["last"]-1]["stage"]
            if first == 4:
                assert batch["at"] >= release["at"]
            else:
                assert batch["at"] <= ballot["sealedAt"]
        records[role] = dict(html_sha256=digest(questionnaire), answer_sha256=digest(path),
                             cards=len(session["votes"]), batches=len(session["batches"]))
    return records


def replay_browsers(roles):
    import replay
    replay.HERE = HERE
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(replay.replay, roles))


def verify_tables():
    import bootstrap
    import check_results
    import audit_alignment
    records = verify_sessions()
    out = HERE/"results"
    summary = a.parse_json(out/"summary.json")
    assert summary["model"] == "GPT-6.3-Astra · Max" and summary["archive_model"] == a.ARCHIVE_MODEL
    check_results.HERE, check_results.ROOT = HERE, out
    check_results.main()
    result = a.parse_json(out/"verification.json")
    for check in result["offline_replay"]:
        role = check["role"]
        sub = summary["submissions"][role]
        assert (check["answers"],check["skipped"]) == (sub["count"],sum(sub["skipped"].values()))
        assert check["finished"] >= sub["submitted"]
    result.update(model=summary["model"], archive_model=summary["archive_model"], sealed_sessions=records)
    (out/"verification.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    bootstrap.ROOT = HERE
    bootstrap.main()
    audit_alignment.HERE, audit_alignment.OUT = HERE, HERE/"alignment"
    audit_alignment.OUT.mkdir(exist_ok=True)
    audit_alignment.sensitivity()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["replay","tables"])
    parser.add_argument("roles", nargs="*")
    args = parser.parse_args()
    if args.action == "replay":
        assert set(args.roles) <= set(answer.KEYS)
        replay_browsers(args.roles or answer.KEYS)
    else:
        verify_tables()
