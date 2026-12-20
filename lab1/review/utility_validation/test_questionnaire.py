"""Check the frozen sample, prefill, real offline downloads and agreement math."""
import argparse
import json
import math
import re
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

import prepare as p

QUESTIONNAIRE = p.HERE / "reviewer/index.html"
CALCULATOR = p.HERE / "organizer/agreement.html"


def read(path):
    return json.loads(path.read_text("utf-8"))


def embedded(path):
    return json.loads(path.read_text("utf-8").split('id="study">', 1)[1].split("</script>", 1)[0])


def check_sampling():
    data, manifest = p.make_bundle()
    assert data == embedded(QUESTIONNAIRE)
    assert json.loads(p.encode(manifest)) == read(p.HERE / "organizer/sampling-manifest.json")
    assert manifest["total"] == len(data["items"]) == 500 and manifest["population"] == 9171
    assert len(manifest["cells"]) == 21
    assert len(set((r["source"], r["method"], r["dialog_id"], r["turn_id"])
                   for r in manifest["records"].values())) == 500
    assert set(Counter(r["source"] for r in manifest["records"].values()).values()) == {166, 167}
    assert set(Counter(r["method"].removesuffix("_1214") for r in manifest["records"].values()).values()) == {71, 72}
    assert sum(len(item["units"]) for item in data["items"]) == 796
    assert sum(s["population"] for s in manifest["strata"].values()) == 9171
    assert sum(s["sample"] for s in manifest["strata"].values()) == 500
    taken = Counter(r["stratum"] for r in manifest["records"].values())
    assert all(taken[k] == s["sample"] and 1 <= s["sample"] <= s["population"]
               for k, s in manifest["strata"].items())
    for cell in manifest["cells"]:
        assert cell["sample"] in (23, 24)
        for field, options in p.LABELS.items():
            for value in options:
                assert bool(cell["sample_labels"][field][value]) == bool(cell["population_labels"][field][value])
    model = embedded(CALCULATOR)["records"]
    assert len(model) == 500
    for source in p.SOURCES:
        def raw(name):
            return [json.loads(line) for line in (p.UTILITY / source / name).read_bytes().splitlines()]

        cases = {(r["method"], r["dialog_id"]): r for r in raw("cases.jsonl")}
        units = {r["dialog_id"]: r["units"] for r in raw("reference_units.jsonl")}
        judgments = {(r.get("method"), r["dialog_id"], r["stage"]): r["response"]
                     for r in raw("judgments.jsonl")}
        for item in data["items"]:
            key = item["id"]
            meta = manifest["records"][key]
            if meta["source"] != source:
                continue
            m, did, tid = meta["method"], meta["dialog_id"], meta["turn_id"]
            case = cases[m, did]
            assert tid in case["changed_turn_ids"] and tid == item["turn_id"]
            assert set(item) == {"id", "turn_id", "units", "prefill", "changes", "context"}
            assert data["contexts"][item["context"]] == [
                [f"A{i}", case["original_a"][f"A{i}"], case["rewritten_a"][f"A{i}"]]
                for i in range(1, case["n_turns"] + 1, 2)]
            assert ["".join(s for s, changed in parts) for parts in item["changes"]] == [
                case["original_a"][tid], case["rewritten_a"][tid]]
            nb = judgments[m, did, "step2_nbif"]
            da = judgments[m, did, "step3_dafc"]
            links = [u for u in units[did] if u["turn_id"] == tid]
            assert item["units"] and item["units"] == [
                {"id": f"U{i}", "quote": u["quote"], "unit": u["unit"]} for i, u in enumerate(links, 1)]
            assert meta["unit_ids"] == {f"U{i}": u["unit_id"] for i, u in enumerate(links, 1)}
            judge = item["prefill"]
            assert judge == meta["judge"] == model[key]
            assert list(judge["unit_retention"].values()) == [
                next(r["label"] for r in nb["unit_retention"] if r["unit_id"] == u["unit_id"]) for u in links]
            index = case["changed_turn_ids"].index(tid)
            assert nb["turn_faithfulness"][index] == {"turn_id": tid, "label": judge["turn_faithfulness"]}
            assert da["turns"][index] == {"turn_id": tid, "act": judge["act"],
                                         "fluency_coherence": judge["fluency_coherence"]}
    return model


def browser_page(browser, url, errors):
    page = browser.new_context(viewport={"width": 1366, "height": 920}).new_page()
    page.set_default_timeout(5000)
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", lambda request: errors.append(request.url) if request.url.startswith("http") else None)
    page.goto(url.as_uri())
    return page


def download(page, selector, folder):
    with page.expect_download() as event:
        page.locator(selector).click()
    target = folder / event.value.suggested_filename
    event.value.save_as(target)
    return target


def start(page):
    expect(page.locator("#guide")).to_contain_text("非 B 实质信息保真度")
    page.locator("#start").click()
    expect(page.locator(".card")).to_have_count(5)
    reviewer = page.locator("#reviewer").inner_text().split()[-1]
    assert re.fullmatch("[A-Z]{5}", reviewer)
    return reviewer


def exercise_ui(browser, errors, folder):
    page = browser_page(browser, QUESTIONNAIRE, errors)
    reviewer = start(page)
    expect(page.locator("#final")).to_be_hidden()
    page.locator("#help").click()
    expect(page.locator("#panel-body")).to_contain_text("DISFLUENT")
    page.keyboard.press("Escape")
    page.locator(".context-btn").first.click()
    expect(page.locator(".context-row.target b")).to_have_text("A29")
    assert page.locator(".context-row.target").evaluate(
        "(el) => el.getBoundingClientRect().bottom < window.innerHeight")
    page.locator("#close").click()
    page.locator(".quote").first.click()
    expect(page.locator("blockquote").first).to_be_visible()
    page.locator("#highlight").uncheck()
    page.locator(".flag").first.click()
    page.locator("#confirm").click()
    expect(page.locator("#page-title")).to_contain_text("第 1 /")
    page.locator(".flag").first.click()
    page.locator("#confirm").click()
    expect(page.locator("#count")).to_contain_text("5 / 500")
    page.locator("#prev").click()
    page.locator(".choice").nth(1).click()
    expect(page.locator("#count")).to_contain_text("0 / 500")
    page.reload()
    expect(page.locator("#highlight")).not_to_be_checked()
    expect(page.locator(".options input").nth(1)).to_be_checked()
    page.locator(".reset").first.click()
    expect(page.locator(".options input").first).to_be_checked()
    page.locator(".choice").nth(1).click()
    page.locator("#pages").click()
    page.locator(".page-grid button").last.click()
    expect(page.locator("#next")).to_be_disabled()
    page.locator("#confirm").click()
    expect(page.locator("#page-title")).to_contain_text("第 1 /")
    backup = download(page, "#backup", folder)
    assert read(backup)["kind"] == "utility_progress"
    other = browser_page(browser, QUESTIONNAIRE, errors)
    other.locator("#file").set_input_files(backup)
    expect(other.locator("#reviewer")).to_contain_text(reviewer)
    expect(other.locator("#count")).to_contain_text("5 / 500")
    expect(other.locator(".options input").nth(1)).to_be_checked()
    other.locator("#reviewer").click()
    other.get_by_role("button", name="生成新编号").click()
    assert reviewer not in other.locator("#reviewer").inner_text()
    expect(other.locator("#count")).to_contain_text("0 / 500")
    other.locator("#reviewer").click()
    other.get_by_role("button", name=reviewer, exact=True).click()
    expect(other.locator("#count")).to_contain_text("5 / 500")
    for width in (1440, 1121, 1024, 768, 375, 320):
        other.set_viewport_size({"width": width, "height": 820})
        assert other.evaluate("document.body.scrollWidth <= innerWidth")
    peer = page.context.new_page()
    peer.goto(QUESTIONNAIRE.as_uri())
    page.locator(".choice").nth(2).click()
    expect(peer.locator("#reload")).to_be_visible()
    peer.locator("#reload").click()
    expect(peer.locator(".options input").nth(2)).to_be_checked()
    peer.close()
    other.close()
    page.close()
    blocked = browser_page(browser, QUESTIONNAIRE, errors)
    blocked.evaluate("() => { Storage.prototype.setItem = () => { throw new Error('quota'); }; }")
    start(blocked)
    expect(blocked.locator("#retry")).to_be_visible()
    assert read(download(blocked, "#backup", folder))["kind"] == "utility_progress"
    blocked.close()


def fill_all(browser, errors, index, model, folder):
    page = browser_page(browser, QUESTIONNAIRE, errors)
    reviewer = start(page)
    # Exercise the actual radio inputs and page confirmation. Include a three-way tie,
    # two humans agreeing against GPT, and a second, distinct unit in the same turn.
    names = ("Q001.U1", "Q001.U2", "Q001.turn_faithfulness", "Q001.act", "Q001.fluency_coherence")
    edits = {}
    for i, key in enumerate(names):
        target = key.split(".")[1]
        field = "unit_retention" if target.startswith("U") else target
        level = 2 if i == 1 and index else index
        page.locator(f'input[name="{key}"]').nth(level).locator("..").click()
        edits[key] = p.LABELS[field][level]
    if index == 2:
        page.reload()
    seen = page.evaluate("""() => {
      const checked = {};
      for (let page = 0; page < 100; page++) {
        if (document.querySelectorAll('.card').length !== 5) throw new Error('page size');
        for (const input of document.querySelectorAll('.card input:checked')) {
          if (input.name in checked) throw new Error('duplicate');
          checked[input.name] = input.value;
        }
        document.querySelector('#confirm').click();
      }
      return checked;
    }""")
    expected = {}
    for qid, ratings in model.items():
        for field in p.TURN_FIELDS:
            expected[f"{qid}.{field}"] = ratings[field]
        for u, v in ratings["unit_retention"].items():
            expected[f"{qid}.{u}"] = v
    expected.update(edits)
    assert seen == expected and len(seen) == 2296
    expect(page.locator("#count")).to_contain_text("500 / 500")
    result = download(page, "#final", folder)
    data = read(result)
    assert data["reviewer_id"] == reviewer and len(data["responses"]) == 500
    assert data["kind"] == "utility_response" and set(data) == {
        "kind", "schema_version", "reviewer_id", "responses", "questionnaire_id"}
    for row in data["responses"]:
        qid = row["id"]
        assert set(row) == {"id", *p.LABELS}
        assert row["unit_retention"] == {
            unit: expected[f"{qid}.{unit}"] for unit in model[qid]["unit_retention"]}
        for field in p.TURN_FIELDS:
            assert row[field] == expected[f"{qid}.{field}"]
    page.close()
    return result


def alpha(items):
    # Independent ordinal reference: mean within-item squared distance divided
    # by the mean over all unordered pairs of pooled ratings without replacement.
    counts = Counter(x for row in items for x in row)
    total = counts.total()

    def distance(i, j):
        i, j = sorted((i, j))
        return (sum(counts[k] for k in range(i, j + 1)) - (counts[i] + counts[j]) / 2) ** 2

    expected = sum(counts[i] * counts[j] * distance(i, j) for i, j in combinations(counts, 2))
    observed = sum(distance(i, j) for row in items for i, j in combinations(row, 2))
    return 1 - (observed / (len(items) * math.comb(len(items[0]), 2))) / (expected / math.comb(total, 2))


def check_math(report, paths, model):
    ratings = [read(path) for path in paths]
    data = {r["reviewer_id"]: {x["id"]: x for x in r["responses"]} for r in ratings}
    assert sorted(data) == report["reviewers"]
    data["GPT"] = model
    for field, levels in p.LABELS.items():
        result = report["fields"][field]
        vectors = {key: [] for key in data}
        for qid in model:
            for key, rows in data.items():
                values = ([rows[qid][field][u] for u in model[qid][field]] if field == "unit_retention"
                          else [rows[qid][field]])
                vectors[key].extend(map(levels.index, values))
        human = list(zip(*(vectors[key] for key in report["reviewers"])))
        assert result["alpha_n"] == len(human)
        assert math.isclose(result["krippendorff_alpha"], alpha(human), abs_tol=1e-12)
        votes = [Counter(row).most_common(1)[0] for row in human]
        assert result["no_human_majority"] == sum(n == 1 for _, n in votes) == 1
        assert len(result["human_pairs"]) == len(result["human_vs_model"]) == 3
        for pair in result["human_pairs"] + result["human_vs_model"] + [result["majority_vs_model"]]:
            if pair == result["majority_vs_model"]:
                a = [v for v, count in votes if count > 1]
                b = [g for g, (_, count) in zip(vectors["GPT"], votes) if count > 1]
            else:
                a, b = vectors[pair["a"]], vectors[pair["b"]]
            assert pair["n"] == len(a)
            assert pair["confusion_matrix"] == confusion_matrix(a, b, labels=[0, 1, 2]).tolist()
            assert math.isclose(pair["weighted_kappa"], cohen_kappa_score(
                a, b, labels=[0, 1, 2], weights="quadratic"), abs_tol=1e-12)
            assert math.isclose(pair["macro_f1"], f1_score(a, b, average="macro"), abs_tol=1e-12)
            assert math.isclose(pair["krippendorff_alpha"], alpha(list(zip(a, b))), abs_tol=1e-12)
            assert math.isclose(pair["exact_agreement"], sum(x == y for x, y in zip(a, b)) / len(a))


def calculator(browser, errors, paths, folder, model):
    page = browser_page(browser, CALCULATOR, errors)
    picker = page.locator("#responses")
    submit = page.locator("#download")
    for issue in ("version", "backup", "duplicate", "missing", "extra", "grade", "count", "same_id"):
        data = read(paths[0])
        if issue == "version":
            data["questionnaire_id"] = "wrong"
        if issue == "backup":
            data["kind"] = "utility_progress"
        if issue == "duplicate":
            data["responses"][-1] = data["responses"][0]
        if issue == "missing":
            del data["responses"][0]["unit_retention"]["U1"]
        if issue == "extra":
            data["responses"][0]["unit_retention"]["U99"] = "LOST"
        if issue == "grade":
            data["responses"][0]["act"] = "RETAINED"
        if issue == "count":
            data["responses"].pop()
        if issue == "same_id":
            data["reviewer_id"] = read(paths[1])["reviewer_id"]
        invalid = folder / "invalid.json"
        invalid.write_text(json.dumps(data), encoding="utf-8")
        picker.set_input_files([invalid, *paths[1:]])
        expect(page.locator("#choose")).to_be_enabled()
        expect(page.locator("#file-error")).to_be_visible()
        expect(submit).to_be_disabled()
    picker.set_input_files(paths[0])
    expect(page.locator("#status")).to_contain_text("1 / 3")
    expect(submit).to_be_disabled()
    picker.set_input_files(paths[1:])
    expect(submit).to_be_enabled()
    expect(page.locator("#results table")).to_have_count(5)
    report = read(download(page, "#download", folder))
    check_math(report, paths, model)
    page.locator("#files button").first.click()
    expect(submit).to_be_disabled()
    expect(page.locator("#results table")).to_have_count(0)
    # Both no variation and no majority must stay well-defined in exported JSON.
    values = page.evaluate("""() => {
      const same = pairMetrics('a','b',[[0,0],[0,0]],['A','B','C']);
      const profiles = ['AAAAA','BBBBB','CCCCC'].map((id, i) => ({id,
        answers: new Map(ids.map(q => [q,{...study.records[q],act:study.labels.act[i]}]))}));
      const act = analyze(profiles).fields.act;
      return [same.krippendorff_alpha, same.weighted_kappa, same.macro_f1,
        act.no_human_majority,act.majority_vs_model.n,act.majority_vs_model.macro_f1];
    }""")
    assert values == [None, None, 1, 500, 0, None]
    page.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    model = check_sampling()
    errors = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        browser = pw.chromium.launch(headless=True, channel=args.channel)
        exercise_ui(browser, errors, folder)
        paths = [fill_all(browser, errors, i, model, folder) for i in range(3)]
        calculator(browser, errors, paths, folder, model)
        browser.close()
    assert not errors, errors
    print(args.channel, "OK: 500 turns, 796 units, 3 complete downloads, 4 dimensions, 28 comparisons.")


if __name__ == "__main__":
    main()
