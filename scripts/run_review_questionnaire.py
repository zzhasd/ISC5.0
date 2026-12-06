"""Run the two experiment-one review questionnaires on localhost."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import threading
import unicodedata
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = {"a-support": "g_a_support", "full": "g_full"}
FIELDS = {"evidence_level": {"E1", "E2", "E3"}, "sensitivity": {"Low", "Medium", "High"}}
AGREEMENT_SCHEMA = "isc-review-agreement-v1"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/app.mjs": ("app.mjs", "text/javascript"),
    "/review.mjs": ("review.mjs", "text/javascript"),
}


def normalized_claim(text):
    return "".join(
        char for char in text
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def pair_candidates(left, right):
    matches = {}
    used = set()
    for kind, key in (("exact", str), ("rough", normalized_claim)):
        for i, claim in enumerate(left):
            if i in matches:
                continue
            value = key(claim["claim"])
            for j, other in enumerate(right):
                if j not in used and value == key(other["claim"]):
                    matches[i] = (j, kind)
                    used.add(j)
                    break

    def right_view(claim):
        return {key: claim[key] for key in ("claim", "evidence")}

    groups = []
    for i, claim in enumerate(left):
        if i in matches:
            j, kind = matches[i]
            other = right[j]
            groups.append({
                "id": f"L{i+1}-R{j+1}", "match": kind, "left": claim, "right": right_view(other),
                "conflicts": [field for field in FIELDS if claim[field] != other[field]],
            })
        else:
            groups.append({"id": f"L{i+1}", "match": None, "left": claim, "right": None, "conflicts": []})
    groups.extend(
        {"id": f"R{j+1}", "match": None, "left": None, "right": right_view(claim), "conflicts": []}
        for j, claim in enumerate(right) if j not in used
    )
    return groups


@lru_cache(maxsize=4)
def load_questionnaire(data_dir, library):
    prefix = LIBRARIES[library]
    dataset = [json.loads(line) for line in (data_dir / "dailydialog100.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids = [row["id"] for row in dataset]
    if len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError("dailydialog100.jsonl 必须包含 100 条编号不同的对话。")

    revision = hashlib.sha256(b"isc-review-candidates-v1\0")
    sources = []
    for model in ("gemini", "gpt"):
        path = data_dir / f"{prefix}_100_{model}.json"
        content = path.read_bytes()
        revision.update(content + b"\0")
        records = json.loads(content.decode("utf-8-sig"))
        by_id = {row["dialog_id"]: row["claims"] for row in records}
        if len(records) != len(ids) or set(by_id) != set(ids):
            raise ValueError(f"{path.name} 中的对话编号与样本不一致。")
        sources.append(by_id)

    dialogs = []
    for row in dataset:
        dialog_id = row["id"]
        turns = []
        for i, text in enumerate(row["turns"], 1):
            speaker = "A" if i % 2 else "B"
            hidden = speaker == "B" and library == "a-support"
            turns.append({"id": f"{speaker}{i}", "text": "[REDACTED]" if hidden else text, "hidden": hidden})
        allowed = {turn["id"]: turn["text"] for turn in turns if not turn["hidden"]}
        left, right = (source[dialog_id] for source in sources)
        if any(not valid_claim(claim, allowed) for claim in left + right):
            raise ValueError(f"{dialog_id} 的候选字段或逐字引文未通过校验。")
        revision.update(json.dumps([dialog_id, turns], ensure_ascii=False).encode("utf-8") + b"\0")
        dialogs.append({"id": dialog_id, "turns": turns, "groups": pair_candidates(left, right)})
    return {"library": library, "revision": revision.hexdigest(), "dialogs": dialogs}


def valid_claim(claim, allowed):
    if not isinstance(claim, dict) or set(claim) != {"claim", "evidence", "evidence_level", "sensitivity"}:
        return False
    if not isinstance(claim["claim"], str) or not re.match(r"^B(?:\b|['’])", claim["claim"].strip()):
        return False
    if any(not isinstance(claim[field], str) or claim[field] not in levels for field, levels in FIELDS.items()):
        return False
    evidence = claim["evidence"]
    return isinstance(evidence, list) and bool(evidence) and all(
        isinstance(item, dict) and set(item) == {"turn_id", "quote"}
        and isinstance(item["turn_id"], str) and item["turn_id"] in allowed
        and isinstance(item["quote"], str) and bool(item["quote"].strip())
        and item["quote"] in allowed[item["turn_id"]]
        for item in evidence
    )


def validate_export(export, questionnaire):
    dialogs = questionnaire["dialogs"]
    rows, agreement = export["rows"], export["agreement"]
    if (agreement["schema"] != AGREEMENT_SCHEMA or agreement["library"] != export["library"]
            or agreement["reviewer"] != export["reviewer"]
            or agreement["source_revision"] != questionnaire["revision"]):
        raise ValueError("审核记录与当前数据版本不一致，请刷新问卷。")
    if len(rows) != len(dialogs) or len(agreement["dialogs"]) != len(dialogs):
        raise ValueError("导出需要包含全部 100 页。")
    for dialog, row, audit in zip(dialogs, rows, agreement["dialogs"]):
        if row["dialog_id"] != dialog["id"] or audit["dialog_id"] != dialog["id"]:
            raise ValueError("导出中的对话顺序或编号有误。")
        allowed = {turn["id"]: turn["text"] for turn in dialog["turns"] if not turn["hidden"]}
        claims = row["claims"]
        if not isinstance(claims, list) or any(not valid_claim(claim, allowed) for claim in claims):
            raise ValueError(f"{dialog['id']} 的属性或逐字引文无效。")
        units = audit["candidates"]
        if [unit["id"] for unit in units] != [group["id"] for group in dialog["groups"]]:
            raise ValueError(f"{dialog['id']} 的候选编号与数据不一致。")
        added_count = audit["added_count"]
        if type(added_count) is not int or added_count < 0:
            raise ValueError("补录条数有误。")
        if any(type(unit["keep"]) is not bool for unit in units):
            raise ValueError("候选保留状态有误。")
        kept = [unit for unit in units if unit["keep"]]
        if len(kept) + added_count != len(claims):
            raise ValueError("属性表和一致性记录的保留条数不同。")
        if any(unit[field] != claim[field] for unit, claim in zip(kept, claims) for field in FIELDS):
            raise ValueError("属性表和一致性记录的分级不同。")


def save_exports(output_dir, names_and_data, replace):
    files = {
        output_dir / name: (json.dumps(content, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        for name, content in names_and_data.items()
    }
    changed = {path: content for path, content in files.items() if not path.exists() or path.read_bytes() != content}
    conflicts = [path.name for path in changed if path.exists()]
    if conflicts and not replace:
        return conflicts

    prepared = {}
    try:
        for path, content in changed.items():
            with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".review-", delete=False) as temporary:
                prepared[path] = Path(temporary.name)
                temporary.write(content)
        for path, temporary in prepared.items():
            if replace:
                os.replace(temporary, path)
            else:
                # An exclusive link also covers a second local server writing the same name.
                os.link(temporary, path)
    finally:
        for temporary in prepared.values():
            temporary.unlink(missing_ok=True)
    return []


def create_server(port=8765, data_dir=ROOT / "data", output_dir=None):
    output_dir = output_dir or data_dir
    export_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, content, mime):
            self.send_response(status)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; form-action 'none'; frame-ancestors 'self'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(content)

        def json_response(self, status, payload):
            self.respond(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ASSETS:
                file, mime = ASSETS[path]
                self.respond(200, (ROOT / "review" / file).read_bytes(), mime)
                return
            library = path.removeprefix("/api/questionnaire/") if path.startswith("/api/questionnaire/") else None
            if library not in LIBRARIES:
                self.json_response(404, {"error": "页面不存在。"})
                return
            try:
                self.json_response(200, load_questionnaire(data_dir, library))
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.json_response(500, {"error": f"读取问卷失败。{error}"})

        def do_POST(self):
            if self.path != "/api/export":
                self.json_response(404, {"error": "页面不存在。"})
                return
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if self.headers.get("Origin") != origin or self.headers.get_content_type() != "application/json":
                self.json_response(403, {"error": "请从本机问卷页面发起导出。"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8_000_000:
                    raise ValueError("导出请求的大小有误。")
                export = json.loads(self.rfile.read(size))
                library, reviewer = export["library"], export["reviewer"]
                if library not in LIBRARIES or not isinstance(reviewer, str) or not re.fullmatch(r"[A-Z]{5}", reviewer):
                    raise ValueError("问卷或审核员编号无效。")
                validate_export(export, load_questionnaire(data_dir, library))
                stem = f"{LIBRARIES[library]}_100_{reviewer}"
                files = {f"{stem}.json": export["rows"], f"review_agreement_{stem}.json": export["agreement"]}
                with export_lock:
                    conflicts = save_exports(output_dir, files, export.get("replace") is True)
                if conflicts:
                    self.json_response(409, {"conflicts": conflicts})
                else:
                    self.json_response(200, {"files": [f"data/{name}" for name in files]})
            except (ValueError, AttributeError, KeyError, TypeError) as error:
                self.json_response(400, {"error": f"导出数据无效。{error}"})
            except FileExistsError:
                self.json_response(409, {"conflicts": list(files)})
            except OSError as error:
                self.json_response(500, {"error": f"写入 data 目录失败，可重试导出。{error}"})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Open the local ISC review questionnaires.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        server = create_server(args.port)
    except OSError as error:
        parser.exit(1, f"无法启动本地问卷。{error}\n")
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"ISC 审核问卷 {url}", flush=True)
    print("保留此窗口，结束后按 Ctrl+C。", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
