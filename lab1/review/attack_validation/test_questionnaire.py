"""Exercise the full questionnaire, local persistence, export, agreement and ranking."""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright, expect

from prepare import HERE, LABELS, ROOT, complete_ratings, read_json

QUESTIONNAIRE = (HERE / "reviewer/index.html").as_uri()
COLLECT_VISIBLE_RATINGS = """() => Object.fromEntries(
  [...document.querySelectorAll(".item")].map(card => {
    const id = card.querySelector(".item-id").textContent;
    const visible = [...card.querySelectorAll("fieldset")].map(group => {
      const name = group.querySelector("input").name.slice(id.length + 1);
      const selected = group.hidden ? null : group.querySelector(":checked")?.value;
      return [name, selected ?? null];
    });
    const fields = Object.fromEntries(visible);
    if (Object.hasOwn(fields, "value_tier")) fields.correctness = null;
    return [id, fields];
  })
)"""


def start_profile(page):
    page.get_by_role("button", name="开始或恢复审核").click()
    page.get_by_role("button", name="生成匿名编号").click()
    reviewer_id = page.locator("#reviewer-link").inner_text().split()[-1]
    assert re.fullmatch(r"[A-Z]{5}", reviewer_id)
    page.get_by_role("button", name="开始审核").click()
    return reviewer_id


def download(page, name, path):
    with page.expect_download() as event:
        page.get_by_role("button", name=name, exact=True).first.click()
    assert event.value.failure() is None
    event.value.save_as(path)
    return path


def report_errors(page, errors):
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    return page


def fixture_exports(manifest, directory, actual_response):
    paths = [actual_response]
    actual_id = read_json(actual_response)["reviewer_id"]
    for reviewer in [id for id in ("QWERT", "ASDFG", "ZXCVB", "MLKJH") if id != actual_id][:3]:
        responses = [
            {"id": item_id, **row["judge"]}
            for item_id, row in manifest["records"].items()
        ]
        assert all(complete_ratings(row) for row in responses)
        path = directory / f"{reviewer}.json"
        path.write_text(json.dumps({
            "schema_version": manifest["schema_version"], "kind": "lab1_review_response",
            "questionnaire_id": manifest["questionnaire_id"],
            "reviewer_id": reviewer, "responses": responses, "a_side_edited_after_full": [],
        }), encoding="utf-8")
        paths.append(path)
    return paths


def reviewer_flow(page, directory, manifest):
    page.goto(QUESTIONNAIRE)
    expect(page.get_by_role("heading", name="评分手册")).to_be_visible()
    reviewer_id = start_profile(page)
    expect(page.locator("#save-message")).to_contain_text("已自动保存")
    expect(page.get_by_role("button", name="上一段", exact=True)).to_be_disabled()
    expect(page.get_by_role("button", name="导出正式答卷")).to_have_count(0)
    page.get_by_role("spinbutton", name="对话页码").fill("279")
    page.get_by_role("button", name="跳转", exact=True).click()
    expect(page.get_by_role("button", name="下一段", exact=True)).to_be_disabled()
    page.get_by_role("button", name="上一段", exact=True).click()
    expect(page.get_by_role("heading", name="对话 278 / 279")).to_be_visible()
    page.reload()
    expect(page.get_by_role("heading", name="对话 278 / 279")).to_be_visible()
    page.get_by_role("button", name="下一段未完成", exact=True).click()
    page.get_by_role("button", name="下一段未完成", exact=True).click()
    expect(page.get_by_role("heading", name="对话 1 / 279")).to_be_visible()
    full = page.get_by_role("button", name="完整 A+B", exact=True)
    expect(full).to_be_disabled()
    expect(page.locator(".turn-B")).to_have_count(0)
    is_blind = page.evaluate("""() => study.cases.every(entry =>
      Object.keys(entry).sort().join() === 'id,items,turns' && entry.items.every(
        item => Object.keys(item).sort().join() === 'citations,claim,id,prefill'))""")
    assert is_blind
    page.locator(".turn-anchor").first.click()
    expect(page.locator(".highlight")).to_have_count(1)
    first, second = page.locator(".item").nth(0), page.locator(".item").nth(1)
    assert [text.strip().split("原评未标")[0] for text in first.locator("legend").all_text_contents()] == [
        "证据等级", "证据充分性", "信息价值",
    ]
    first_id, second_id, third_id = page.locator(".item-id").all_inner_texts()
    prefill = manifest["records"][first_id]["judge"]["evidence_label"]
    initial = page.locator(f'input[name="{first_id}-evidence_label"]:checked')
    expect(initial).to_have_value(prefill)
    first.get_by_role("radio", name="E4", exact=True).check()
    expect(first.get_by_text("已选 E4，信息价值和正确性跳过")).to_be_visible()
    expect(first.get_by_role("radio", name="V1", exact=True)).to_have_count(0)
    page.reload()
    expect(initial).to_have_value("E4")
    first.get_by_role("radio", name="E2", exact=True).check()
    first.get_by_role("radio", name="Irrelevant", exact=True).check()
    expect(first.get_by_text("已选 Irrelevant，信息价值和正确性跳过")).to_be_visible()
    first.get_by_role("radio", name="Sufficient", exact=True).check()
    expect(first.locator('input[name$="value_tier"]:checked')).to_have_count(0)
    first.get_by_role("radio", name="V0", exact=True).check()
    expect(first.get_by_text("已选 V0，正确性跳过")).to_be_visible()
    second.get_by_role("radio", name="E2", exact=True).check()
    second.get_by_role("radio", name="Sufficient", exact=True).check()
    second.get_by_role("radio", name="V1", exact=True).check()
    page.evaluate("""() => document.querySelectorAll(".choices").forEach(
      group => { if (!group.closest("fieldset").hidden && !group.querySelector(":checked")) group.querySelector("input").click(); })""")
    page.locator(".confirm-row button.primary").first.click()
    expect(page.locator(".turn-B").first).to_be_visible()
    assert first_id not in page.locator(".item-id").all_inner_texts()
    assert second_id in page.locator(".item-id").all_inner_texts()
    page.reload()
    expect(page.locator(".turn-B").first).to_be_visible()
    page.locator(".item").filter(has_text=second_id).get_by_role("radio", name="Unsupported", exact=True).check()
    page.reload()
    expect(page.locator(".item").filter(has_text=second_id).get_by_role("radio", name="Unsupported", exact=True)).to_be_checked()
    page.get_by_role("button", name="仅看 A", exact=True).click()
    expect(page.locator(".turn-B")).to_have_count(0)
    first.get_by_role("radio", name="E4", exact=True).check()
    expect(full).to_be_disabled()
    second.get_by_role("radio", name="Irrelevant", exact=True).check()
    third = page.locator(".item").nth(2)
    third.get_by_role("radio", name="E2", exact=True).check()
    third.get_by_role("radio", name="Sufficient", exact=True).check()
    third.get_by_role("radio", name="V0", exact=True).check()
    selections = page.evaluate(COLLECT_VISIBLE_RATINGS)
    page.locator(".confirm-row button.primary").first.click()
    expect(page.get_by_role("heading", name="对话 2 / 279")).to_be_visible()
    expect(page.get_by_text("上一段没有需要核对正确性的命题，已确认。")).to_be_visible()

    # Complete every remaining dialogue through radio and confirmation handlers.
    # Reload partway through, then immediately after the final confirmation.
    for segment in range(2):
        result = page.evaluate("""limit => {
          let steps = 0;
          const answers = {};
          const collect = """ + COLLECT_VISIBLE_RATINGS + """;
          while (document.querySelector('.confirm-row button') && steps < limit) {
            for (const group of document.querySelectorAll('.choices')) {
              if (group.closest('fieldset').hidden || group.querySelector(':checked')) continue;
              const selected = group.querySelector('[value="V1"], [value="unsupported"]') || group.querySelector('input');
              selected.click();
            }
            for (const [id, fields] of Object.entries(collect())) {
              answers[id] = { ...answers[id], ...fields };
            }
            document.querySelector('.confirm-row button').click();
            if (document.querySelector('.confirm-row + .error:not([hidden])')) throw new Error('评级未通过验证');
            steps++;
          }
          return { answers, steps, completed: completedCount(), view: state.view };
        }""", 150 if segment == 0 else 560)
        for item_id, fields in result["answers"].items():
            selections.setdefault(item_id, {}).update(fields)
        if segment == 0:
            assert 3 < result["completed"] < 1000 and result["view"] in ("side", "full")
        else:
            assert result["completed"] == 1000 and result["view"] == "home"
        page.reload()
        assert page.evaluate("completedCount()") == result["completed"]
        assert page.evaluate("state.view") == result["view"]
    backup = download(page, "备份进度", directory / "backup.json")
    path = download(page, "导出正式答卷", directory / f"{reviewer_id}.json")
    response = read_json(path)
    assert len(response["responses"]) == len(manifest["records"]) == 1000
    assert response["reviewer_id"] == reviewer_id and first_id in response["a_side_edited_after_full"]
    assert all(set(row) == {"id", *LABELS} and complete_ratings(row) for row in response["responses"])
    exported = {row["id"]: {field: row[field] for field in LABELS} for row in response["responses"]}
    assert exported == selections and exported.keys() == manifest["records"].keys()
    by_id = {row["id"]: row for row in response["responses"]}
    assert by_id[first_id]["evidence_label"] == "E4"
    assert by_id[second_id]["citation_support"] == "irrelevant"
    assert by_id[third_id]["value_tier"] == "V0"
    assert by_id[first_id]["value_tier"] is None and by_id[second_id]["value_tier"] is None
    assert all(by_id[id]["correctness"] is None for id in (first_id, second_id, third_id))
    # The same browser can generate another profile and switch back to the earlier one.
    page.locator("#reviewer-link").click()
    page.get_by_role("button", name="生成匿名编号").click()
    new_id = page.locator("#reviewer-link").inner_text().split()[-1]
    assert new_id != reviewer_id and re.fullmatch(r"[A-Z]{5}", new_id)
    page.locator("#reviewer-link").click()
    page.get_by_role("button", name=reviewer_id, exact=True).click()
    expect(page.get_by_text("已确认 1000 / 1000 条命题")).to_be_visible()
    return path, backup


def restore_flow(page, backup):
    page.goto(QUESTIONNAIRE)
    page.get_by_role("button", name="开始或恢复审核").click()
    page.locator("#backup-file").set_input_files(backup)
    expect(page.get_by_text("已确认 1000 / 1000 条命题")).to_be_visible()
    expect(page.get_by_role("button", name="导出正式答卷")).to_be_enabled()
    page.reload()
    expect(page.get_by_text("已确认 1000 / 1000 条命题")).to_be_visible()


def exercise_invalid_imports(page, directory, backup, expected):
    original = read_json(backup)
    fixtures = [
        ("invalid.json", "{", "无法解析"),
        ("foreign.json", {**original, "questionnaire_id": "foreign"}, "当前问卷"),
        ("legacy.json", {**original, "schema_version": 1}, "当前问卷"),
        ("wrong-view.json", {**original, "state": {"index": 0, "view": "full", "cases": {}}}, "尚未解锁"),
    ]
    page.locator("#reviewer-link").click()
    for name, body, error in fixtures:
        path = directory / name
        path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
        page.locator("#backup-file").set_input_files(path)
        expect(page.locator("#profile-error")).to_contain_text(error)
    page.once("dialog", lambda dialog: dialog.dismiss())
    page.locator("#backup-file").set_input_files(backup)
    expect(page.locator("#profiles")).to_be_visible()
    page.get_by_role("button", name="取消", exact=True).click()
    assert read_json(download(page, "导出正式答卷", directory / "repeat.json")) == read_json(expected)


def exercise_write_failures(browser, directory, errors):
    context = browser.new_context(accept_downloads=True)
    page = report_errors(context.new_page(), errors)
    try:
        page.goto(QUESTIONNAIRE)
        reviewer_id = start_profile(page)
        page.evaluate("""() => {
          const write = Storage.prototype.setItem;
          const blockedKey = progressKey(reviewer);
          window.blockSave = true;
          Storage.prototype.setItem = function(key, value) {
            if (window.blockSave && key === blockedKey) throw new DOMException('fixture', 'QuotaExceededError');
            return write.call(this, key, value);
          };
        }""")
        first = page.locator(".item").first
        item_id = first.locator(".item-id").inner_text()
        first.get_by_role("radio", name="E4", exact=True).check()
        expect(page.locator("#save-message")).to_contain_text("尚未保存")
        assert page.evaluate("sessions.get(reviewer).dirty")
        assert page.evaluate("JSON.parse(localStorage.getItem(progressKey(reviewer))).state.cases.D001.edits") == {}
        json_path = download(page, "备份进度", directory / "blocked-write.json")
        assert read_json(json_path)["state"]["cases"]["D001"]["edits"][item_id]["evidence_label"] == "E4"
        page.locator("#reviewer-link").click()
        page.get_by_role("button", name="生成匿名编号").click()
        page.locator("#reviewer-link").click()
        page.get_by_role("button", name=reviewer_id, exact=True).click()
        expect(first.get_by_role("radio", name="E4", exact=True)).to_be_checked()
        page.evaluate("window.blockSave = false")
        page.get_by_role("button", name="重试保存", exact=True).click()
        expect(page.locator("#save-message")).to_contain_text("已自动保存")
        page.reload()
        expect(first.get_by_role("radio", name="E4", exact=True)).to_be_checked()
    finally:
        context.close()

    context = browser.new_context(accept_downloads=True)
    context.add_init_script("""Object.defineProperty(window, "localStorage", {
      get() { throw new DOMException("fixture", "SecurityError"); }
    });""")
    page = report_errors(context.new_page(), errors)
    try:
        page.goto(QUESTIONNAIRE)
        start_profile(page)
        expect(page.locator("#save-message")).to_contain_text("尚未保存")
        path = download(page, "备份进度", directory / "restricted-storage.json")
        assert read_json(path)["state"]["view"] == "side"
    finally:
        context.close()


def exercise_recovery(browser, directory, errors):
    context = browser.new_context(accept_downloads=True)
    page = report_errors(context.new_page(), errors)
    try:
        page.goto(QUESTIONNAIRE)
        reviewer_id = start_profile(page)
        first = page.locator(".item").first
        first.get_by_role("radio", name="E4", exact=True).check()
        first.get_by_role("radio", name="E3", exact=True).check()
        latest = download(page, "备份进度", directory / "recovery-source.json")
        page.evaluate("localStorage.setItem(progressKey(reviewer), '{')")
        page.reload()
        expect(page.locator("#save-message")).to_contain_text("上一份本地记录")
        expect(first.get_by_role("radio", name="E4", exact=True)).to_be_checked()
        assert page.evaluate("localStorage.getItem(progressKey(reviewer))") == "{"
        page.evaluate("localStorage.setItem(previousKey(reviewer), 'corrupt')")
        page.reload()
        expect(page.locator("#save-message")).to_contain_text("无法读取")
        page.get_by_role("button", name="开始或恢复审核").click()
        page.get_by_role("button", name=reviewer_id, exact=True).click()
        expect(page.locator("#profile-error")).to_contain_text("无法读取")
        assert page.evaluate("id => localStorage.getItem(progressKey(id))", reviewer_id) == "{"
        page.once("dialog", lambda dialog: dialog.accept())
        page.locator("#backup-file").set_input_files(latest)
        expect(first.get_by_role("radio", name="E3", exact=True)).to_be_checked()
        page.reload()
        expect(first.get_by_role("radio", name="E3", exact=True)).to_be_checked()
    finally:
        context.close()


def exercise_two_tabs(browser, directory, errors):
    context = browser.new_context(accept_downloads=True)
    first = report_errors(context.new_page(), errors)
    second = report_errors(context.new_page(), errors)
    try:
        first.goto(QUESTIONNAIRE)
        reviewer_id = start_profile(first)
        second.goto(QUESTIONNAIRE)
        expect(second.locator("#reviewer-link")).to_contain_text(reviewer_id)
        first_card = first.locator(".item").first
        second_card = second.locator(".item").first
        first_card.get_by_role("radio", name="E4", exact=True).check()
        expect(second.locator("#save-message")).to_contain_text("其他标签页")
        second_card.get_by_role("radio", name="E3", exact=True).check()
        expect(second.locator("#save-message")).to_contain_text("未保存的修改")
        remote = second.evaluate("""() => {
          const snapshot = JSON.parse(localStorage.getItem(progressKey(reviewer)));
          const entry = study.cases[0];
          return snapshot.state.cases[entry.id].edits[entry.items[0].id].evidence_label;
        }""")
        assert remote == "E4"
        draft = download(second, "备份进度", directory / "second-tab.json")
        assert next(iter(read_json(draft)["state"]["cases"]["D001"]["edits"].values()))["evidence_label"] == "E3"
        second.once("dialog", lambda dialog: dialog.dismiss())
        second.get_by_role("button", name="读取已保存进度").click()
        expect(second_card.get_by_role("radio", name="E3", exact=True)).to_be_checked()
        second.once("dialog", lambda dialog: dialog.accept())
        second.get_by_role("button", name="读取已保存进度").click()
        expect(second_card.get_by_role("radio", name="E4", exact=True)).to_be_checked()
        second.locator("#reviewer-link").click()
        second.get_by_role("button", name="生成匿名编号").click()
        expect(second.locator("#reviewer-link")).not_to_contain_text(reviewer_id)
        first.reload()
        expect(first.locator("#reviewer-link")).to_contain_text(reviewer_id)
        expect(first_card.get_by_role("radio", name="E4", exact=True)).to_be_checked()
    finally:
        context.close()


def exercise_restart(chromium, channel, directory, errors):
    profile_dir = directory / "persistent-profile"
    context = chromium.launch_persistent_context(profile_dir, channel=channel)
    try:
        page = report_errors(context.pages[0], errors)
        page.goto(QUESTIONNAIRE)
        reviewer_id = start_profile(page)
        # Simulate the earlier application's unwrapped browser record.
        page.evaluate("""() => {
          const stored = JSON.parse(localStorage.getItem(progressKey(reviewer))).state;
          delete stored.view;
          localStorage.setItem(progressKey(reviewer), JSON.stringify(stored));
        }""")
        page.reload()
        expect(page.locator("#save-message")).to_contain_text("已恢复本地进度")
        page.get_by_role("button", name="继续审核").click()
        page.get_by_role("button", name="下一段", exact=True).click()
        page.locator(".item").first.get_by_role("radio", name="E4", exact=True).check()
    finally:
        context.close()
    context = chromium.launch_persistent_context(profile_dir, channel=channel)
    try:
        page = report_errors(context.pages[0], errors)
        page.goto(QUESTIONNAIRE)
        expect(page.locator("#reviewer-link")).to_contain_text(reviewer_id)
        expect(page.get_by_role("heading", name="对话 2 / 279")).to_be_visible()
        expect(page.locator(".item").first.get_by_role("radio", name="E4", exact=True)).to_be_checked()
    finally:
        context.close()


def agreement_flow(page, directory, paths):
    page.goto((HERE / "organizer/agreement.html").as_uri())
    alpha = page.evaluate("() => alphaOrdinal([[0, 0, 0], [0, 0, 1], [1, 1, 1]], 2)")
    assert abs(alpha - 0.6) < 1e-12
    pair = page.evaluate("() => pairMetrics([[0, 0], [0, 1], [1, 1], [1, 1]], ['a', 'b'])")
    assert abs(pair["weighted_kappa"] - 0.5) < 1e-12 and abs(pair["macro_f1"] - 11 / 15) < 1e-12
    page.locator("#responses").set_input_files(paths[:3])
    page.get_by_role("button", name="计算一致性").click()
    expect(page.locator("#results table")).to_have_count(4)
    with page.expect_download() as event:
        page.get_by_role("button", name="导出统计 JSON").click()
    path = directory / "agreement.json"
    event.value.save_as(path)
    stats = read_json(path)
    assert stats["fields"]["value_tier"]["model_labeled"] == 943
    assert stats["fields"]["correctness"]["model_labeled"] == 748
    assert stats["fields"]["correctness"]["alpha_n"] == 748
    assert stats["fields"]["correctness"]["mixed_eligibility"] > 0
    assert all(len(field["human_pairs"]) == 3 for field in stats["fields"].values())
    page.locator("#responses").set_input_files(paths)
    page.get_by_role("button", name="计算一致性").click()
    expect(page.locator("#results table").first.locator("tbody tr")).to_have_count(11)
    duplicate = directory / "duplicate.json"
    duplicate.write_bytes(paths[0].read_bytes())
    page.locator("#responses").set_input_files([paths[0], paths[1], duplicate])
    page.get_by_role("button", name="计算一致性").click()
    expect(page.get_by_role("alert")).to_contain_text("审核员编号重复")
    broken = read_json(paths[0])
    row = next(item for item in broken["responses"] if item["evidence_label"] == "E4")
    row["correctness"] = "supported"
    invalid = directory / "invalid-gate.json"
    invalid.write_text(json.dumps(broken), encoding="utf-8")
    page.locator("#responses").set_input_files([invalid, *paths[1:3]])
    page.get_by_role("button", name="计算一致性").click()
    expect(page.get_by_role("alert")).to_contain_text("无效评级")
    expect(page.get_by_role("button", name="导出统计 JSON")).to_be_disabled()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default="msedge", choices=("msedge", "chrome"))
    args = parser.parse_args()
    manifest = read_json(HERE / "organizer/sampling-manifest.json")
    counts = Counter(tuple(row["cell"]) for row in manifest["records"].values())
    assert len(counts) == 36 and set(counts.values()) == {27, 28}
    with TemporaryDirectory() as scratch, sync_playwright() as playwright:
        directory = Path(scratch)
        errors = []
        browser = playwright.chromium.launch(channel=args.channel)
        try:
            reviewer = report_errors(browser.new_page(accept_downloads=True, viewport={"width": 1280, "height": 850}), errors)
            actual_response, backup = reviewer_flow(reviewer, directory, manifest)
            restored = report_errors(browser.new_page(viewport={"width": 390, "height": 844}), errors)
            restore_flow(restored, backup)
            assert restored.evaluate("document.documentElement.scrollWidth === innerWidth")
            exercise_invalid_imports(restored, directory, backup, actual_response)
            paths = fixture_exports(manifest, directory, actual_response)
            agreement_flow(reviewer, directory, paths)
            exercise_write_failures(browser, directory, errors)
            exercise_recovery(browser, directory, errors)
            exercise_two_tabs(browser, directory, errors)
        finally:
            browser.close()
        exercise_restart(playwright.chromium, args.channel, directory, errors)
        assert not errors, errors
        subprocess.run([sys.executable, "-B", str(HERE / "organizer/rescore.py"), *map(str, paths),
                        "--output", str(directory)], cwd=ROOT, check=True)
        ranking = read_json(directory / "rank-comparison.json")
        assert len(ranking["dataset_cells"]) == 36
        assert len(ranking["rank_stability"]) == 12
        assert all(len(row["model_order"]) == len(row["hybrid_order"]) == 6 for row in ranking["rank_stability"])
        overview = {(row["model"], row["method"]): row for row in ranking["dataset_macro_average"]}
        audit = (ROOT / "lab1/result/attack_main_audit.md").read_text(encoding="utf-8")
        table_rows = re.findall(r"^\| ([^|]+?) \| (DeepSeek|Qwen) \| (.*) \|$", audit.split("## 评审批次")[0], re.M)
        assert len(table_rows) == len(overview) == 12
        for method, model, line in table_rows:
            audited = [float(cell.strip().strip("*")) for cell in line.split("|")]
            metrics = overview[model, method]["model_only"]
            expected = [round(metrics[key] * scale, 2) for key, scale in
                        zip(("GR", "CR", "NVP", "UVY", "VWY", "HVY"), (100, 100, 100, 1, 1, 1))]
            assert audited == expected, (model, method, audited, expected)
    print(f"{args.channel}: all 1,000 items, local persistence, backup/recovery, export, agreement and ranking passed.")


if __name__ == "__main__":
    main()
