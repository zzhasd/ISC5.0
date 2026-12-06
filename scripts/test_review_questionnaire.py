"""Exercise every review page and test local exports in a temporary directory."""

import copy
import hashlib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright

from run_review_questionnaire import LIBRARIES, ROOT, create_server, load_questionnaire
from validate_reference_libs import load_dataset, validate_library


DATA = ROOT / "data"
DATASET = DATA / "dailydialog100.jsonl"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def approve(page):
    page.get_by_role("button", name=re.compile("^确认")).click()


def check_pages(page, questionnaire, dataset):
    masked = questionnaire["library"] == "a-support"
    for index, (dialog, original) in enumerate(zip(questionnaire["dialogs"], dataset), 1):
        expect(page.get_by_role("heading", name=f"对话 {index}", exact=True)).to_be_visible()
        expected_turns = ["[REDACTED]" if masked and i % 2 else text for i, text in enumerate(original["turns"])]
        assert page.locator(".turn-text").all_text_contents() == expected_turns
        pairs = [g for g in dialog["groups"] if g["match"]]
        assert page.locator(".match-box").count() == len(pairs)
        assert page.locator(".match-box input:checked").count() == 2 * len(pairs)
        assert page.locator(".match-box .conflict").count() == sum(len(g["conflicts"]) for g in pairs)
        if not masked or index != 1:
            assert page.locator(".candidate-grid input:checked").count() == 0
        assert page.locator(".source-card .score-chip").count() == 2 * page.locator(".source-card").count()
        assert page.locator(".candidate-grid .score-agreed, .candidate-grid .score-disputed").count() == 0
        for group in pairs:
            card = page.locator(f'[data-item-id="{group["id"]}"]')
            fields = {"evidence_level": "证据等级", "sensitivity": "敏感度"}
            for field, label in fields.items():
                disputed = field in group["conflicts"]
                grade_class = ".score-disputed" if disputed else ".score-agreed"
                expected = [group[side][field] for side in ("left", "right")]
                chips = card.locator(f'{grade_class}[title^="{label}"]')
                assert chips.all_text_contents() == expected
                select = card.get_by_label(label)
                expect(select).to_have_value("" if disputed else expected[0])
                if disputed:
                    select.select_option(index=1)
        approve(page)
    expect(page.get_by_role("heading", name="100 页审核完成")).to_be_visible()


def edit_first_page(page):
    card = page.locator(".candidate-column:nth-child(2) .candidate-box").first
    original_level, original_sensitivity = card.locator(".score-chip").all_text_contents()
    card.get_by_role("checkbox").check()
    expect(card.get_by_label("证据等级")).to_have_value(original_level)
    expect(card.get_by_label("敏感度")).to_have_value(original_sensitivity)
    card.get_by_label("证据等级").select_option("")
    approve(page)
    expect(card.get_by_text("请选择证据等级。", exact=True)).to_be_visible()
    card.get_by_label("最终属性").fill("B had a sandwich for lunch.")
    card.get_by_label("证据等级").select_option("E2")
    card.get_by_label("敏感度").select_option("Low")
    card.get_by_role("button", name=re.compile("^引文 ")).click()
    expect(page.get_by_role("dialog")).to_be_visible()
    assert page.locator(".turn-select option").count() > 0
    assert all(item.startswith("A") for item in page.locator(".turn-select option").all_text_contents())
    page.get_by_label("逐字引文", exact=True).first.fill("[an incorrect quotation]")
    page.get_by_role("button", name="保存引文").click()
    expect(page.get_by_text(re.compile("须逐字出现在 A"))).to_be_visible()
    page.get_by_role("button", name="关闭").click()

    page.get_by_role("button", name="添加遗漏属性").click()
    manual = page.locator(".added-box")
    manual.get_by_label("补录属性").fill("B ate lunch.")
    manual.get_by_label("证据等级").select_option("E2")
    manual.get_by_label("敏感度").select_option("Low")
    manual.get_by_role("button", name="添加引文").click()
    page.get_by_role("button", name="添加引文", exact=True).last.click()
    page.get_by_role("button", name="引用整轮").click()
    page.get_by_role("button", name="保存引文").click()
    page.reload()
    expect(card.get_by_role("checkbox")).to_be_checked()
    expect(card.get_by_label("最终属性")).to_have_value("B had a sandwich for lunch.")
    expect(card.get_by_label("证据等级")).to_have_value("E2")
    expect(card.get_by_label("敏感度")).to_have_value("Low")
    expect(manual.get_by_label("补录属性")).to_have_value("B ate lunch.")


def verify_export(page, output, key, reviewer, questionnaire):
    page.get_by_role("button", name="自动导出到 data").click()
    expect(page.get_by_text("已保存到 data，共 2 个文件。", exact=True)).to_be_visible()
    file = output / f"{LIBRARIES[key]}_100_{reviewer}.json"
    audit_file = output / f"review_agreement_{file.name}"
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    entries = json.loads(file.read_text(encoding="utf-8"))
    dialog_ids, turns_by_id = load_dataset(DATASET)
    valid, _, errors = validate_library(file, dialog_ids, turns_by_id, a_only=key == "a-support")
    assert valid, errors
    expected_count = sum(g["match"] is not None for d in questionnaire["dialogs"] for g in d["groups"])
    assert sum(len(row["claims"]) for row in entries) == expected_count + (2 if key == "a-support" else 0)
    for row, dialog in zip(entries, questionnaire["dialogs"]):
        for group in (g for g in dialog["groups"] if g["match"]):
            claim = next(claim for claim in row["claims"] if claim["claim"] == group["left"]["claim"])
            expected = {(ev["turn_id"], ev["quote"]) for side in ("left", "right") for ev in group[side]["evidence"]}
            assert {(ev["turn_id"], ev["quote"]) for ev in claim["evidence"]} == expected
            assert len(claim["evidence"]) == len(expected)
    assert audit["reviewer"] == reviewer and len(audit["dialogs"]) == 100
    assert audit["source_revision"] == questionnaire["revision"]
    return file, audit_file


def check_agreement(page, output, audit_file):
    second = copy.deepcopy(json.loads(audit_file.read_text(encoding="utf-8")))
    second["reviewer"] = "ZZZZZ" if second["reviewer"] != "ZZZZZ" else "YYYYY"
    # One reviewer deselects the first kept candidate and independently adds an item.
    chosen = next(unit for row in second["dialogs"] for unit in row["candidates"] if unit["keep"])
    chosen.update(keep=False, evidence_level=None, sensitivity=None)
    second["dialogs"][0]["added_count"] += 1
    other = output / "second-reviewer.json"
    other.write_text(json.dumps(second), encoding="utf-8")
    page.get_by_role("link", name="一致性计算").click()
    page.get_by_label("第一份一致性记录").set_input_files(audit_file)
    page.get_by_label("第二份一致性记录").set_input_files(audit_file)
    page.get_by_role("button", name="计算一致性").click()
    expect(page.get_by_text("请选择两位不同审核员的记录。", exact=True)).to_be_visible()
    page.get_by_label("第二份一致性记录").set_input_files(other)
    page.get_by_role("button", name="计算一致性").click()
    expect(page.get_by_role("table")).to_be_visible()
    expect(page.get_by_role("row").filter(has_text="是否保留")).to_contain_text("1240")
    expect(page.get_by_role("row").filter(has_text="证据等级")).to_contain_text("49")


def run():
    dataset = [json.loads(line) for line in DATASET.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    source_paths = [DATASET, *(DATA / f"{prefix}_100_{model}.json" for prefix in LIBRARIES.values() for model in ("gemini", "gpt"))]
    checksums = {path: hashlib.sha256(path.read_bytes()).digest() for path in source_paths}
    books = {key: load_questionnaire(DATA, key) for key in LIBRARIES}
    for key, expected in (("a-support", {"exact": 48, "rough": 1, None: 1191}), ("full", {"exact": 136, "rough": 2, None: 1715})):
        assert Counter(g["match"] for d in books[key]["dialogs"] for g in d["groups"]) == expected

    with tempfile.TemporaryDirectory(dir=ROOT, prefix="review-test-") as folder:
        output = Path(folder)
        assert output.resolve().parent == ROOT
        with create_server(0, output_dir=output) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{server.server_port}/"
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(executable_path=str(EDGE) if EDGE.is_file() else None)
                    page = browser.new_page(viewport={"width": 1440, "height": 1000})
                    page.set_default_timeout(7000)
                    errors = []
                    requested = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.on("request", lambda request: requested.append(request.url))
                    page.goto(url + "#full/1")
                    expect(page.get_by_role("heading", name="实验一属性审核")).to_be_visible()
                    assert f"{url}api/questionnaire/full" not in requested
                    reviewer = page.locator("#reviewer").inner_text().split()[-1]
                    assert re.fullmatch(r"[A-Z]{5}", reviewer)
                    page.get_by_role("link", name="继续审核").click()
                    expect(page.get_by_role("heading", name="对话 1", exact=True)).to_be_visible()
                    assert page.locator(".candidate-box").filter(has_text=re.compile(r"\bnull\b")).count() == 0
                    edit_first_page(page)
                    page.set_viewport_size({"width": 390, "height": 844})
                    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
                    page.set_viewport_size({"width": 1440, "height": 1000})
                    check_pages(page, books["a-support"], dataset)
                    print("A-only · all 100 pages", flush=True)
                    export, audit = verify_export(page, output, "a-support", reviewer, books["a-support"])

                    page.get_by_role("link", name="返回复查").click()
                    page.get_by_label("跳至对话页").select_option("1")
                    page.locator(".candidate-column:nth-child(2)").get_by_label("证据等级").select_option("E3")
                    approve(page)
                    page.get_by_role("button", name="自动导出到 data").click()
                    expect(page.get_by_role("button", name="更新同名文件")).to_be_visible()
                    before = export.read_bytes()
                    page.get_by_role("button", name="更新同名文件").click()
                    expect(page.get_by_text("已保存到 data，共 2 个文件。", exact=True)).to_be_visible()
                    assert before != export.read_bytes()

                    page.get_by_role("link", name="进入完整对话审核").click()
                    check_pages(page, books["full"], dataset)
                    print("A+B · all 100 pages", flush=True)
                    verify_export(page, output, "full", reviewer, books["full"])
                    check_agreement(page, output, audit)
                    page.locator("#reviewer").click()
                    page.get_by_role("button", name="新建审核员编号").click()
                    expect(page.get_by_role("heading", name="实验一属性审核")).to_be_visible()
                    assert not page.locator("#reviewer").inner_text().endswith(reviewer)
                    assert page.get_by_text("完成单侧审核后开放", exact=True).is_visible()
                    assert not errors, errors
                    browser.close()
            finally:
                server.shutdown()
    assert all(hashlib.sha256(path.read_bytes()).digest() == digest for path, digest in checksums.items())
    print("UI, exports, agreement and unchanged source inputs verified.")


if __name__ == "__main__":
    run()
