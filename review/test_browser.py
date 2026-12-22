"""Exercise the shipped HTML with no network, from a temporary browser profile."""
import argparse
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright
import aggregate as a
from test_audit import simulate


def download(page, selector, target):
    with page.expect_download(timeout=8000) as event:
        page.locator(selector).click()
    event.value.save_as(target)
    return json.loads(target.read_text(encoding="utf-8"))


def open_page(browser, role, errors):
    ctx = browser.new_context(offline=True, viewport=dict(width=1366, height=768))
    page = ctx.new_page()
    page.on("pageerror", lambda x: errors.append(str(x)))
    page.on("request", lambda req: errors.append(req.url) if req.url.startswith("http") else None)
    page.set_default_timeout(6000)
    page.goto((a.HERE/"问卷"/(role+".html")).as_uri())
    assert page.locator("#blind").inner_text().startswith("#")
    return ctx, page


def exercise_previews(browser, tmp, errors):
    ctx, page = open_page(browser,"R1",errors)
    labels=page.locator('[data-field="e"] .choice > span').all_inner_texts()
    assert labels[1].startswith("E2 间接推断") and labels[2].splitlines()==["E3 线索较弱","比较弱的间接推断"]
    # Pause on a partial answer, deliberately leaving the first question open.
    page.click("#later")
    page.keyboard.press("2")
    page.click("#star")
    original=page.evaluate("state.cursor")
    total=page.locator("#total").inner_text()
    for stage in (1,2,3,4):
        page.click(f'[data-stage="{stage}"]')
        assert page.locator("#remaining").inner_text()=="只读预览"
        assert page.locator("#prev").is_disabled()
        assert page.locator("#star").is_disabled()
        assert page.locator("#question .choice").count()>0
        assert not page.locator("#question .choice:enabled").count()
        assert not page.locator(".turn.b").count()
        assert page.evaluate("hidden===undefined")
        if stage==4:
            assert "B 侧暂隐藏" in page.locator("#mode").inner_text()
            assert page.locator('[data-field="f"]').is_visible()
            assert page.locator(".turn").count()>0
        page.click(".notes summary")
        assert not page.locator("#question textarea").first.is_editable()
        page.click(".notes summary")
        before=page.evaluate("JSON.stringify(state)")
        page.keyboard.press("ArrowDown")
        page.keyboard.press("1")
        page.keyboard.press("f")
        page.evaluate("()=>{last-=5000;tick()}")
        first=page.locator("#blind").inner_text()
        page.keyboard.press("ArrowRight")
        assert first!=page.locator("#blind").inner_text()
        page.keyboard.press("ArrowLeft")
        assert first==page.locator("#blind").inner_text()
        page.click("#index")
        assert page.locator("#filter").is_hidden()
        page.fill("#search",page.evaluate("rowsFor(current.stage)[2].id"))
        page.locator("#jumpList button").first.click()
        assert page.locator("#index").inner_text().startswith("3 /")
        assert page.evaluate("JSON.stringify(state)")==before
        assert page.locator("#total").inner_text()==total
        assert page.evaluate("current.stage")==stage
    draft=download(page,"#backup",tmp/"preview.json")
    assert draft["cursor"]==original and draft["answers"]=={original+".e":"E2"}
    assert not draft["notes"] and draft["flags"]=={original:True}
    page.click("#later")
    assert page.evaluate("current.id")==original
    assert page.locator('[data-field="c"].current').is_visible()
    page.click('[data-stage="3"]')
    page.reload()
    assert page.evaluate("current.id")==original
    assert page.locator("#question .choice").first.is_enabled()
    page.set_viewport_size(dict(width=360,height=800))
    page.click("#menu")
    page.click('[data-stage="4"]')
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.click("#later")
    page.set_viewport_size(dict(width=1366,height=768))
    # A gated-out fact must disappear from the preview even before the section opens.
    page.click('[data-d="e"][data-i="3"]')
    blocked=page.evaluate("Object.keys(excluded).find(k=>k.endsWith('.f')).split('.')[0]")
    page.click('[data-stage="4"]')
    assert not page.evaluate("id=>rowsFor(4).some(c=>c.id===id)",blocked)
    page.click("#later")
    page.click('[data-d="e"][data-i="1"]')
    assert page.evaluate("id=>rowsFor(4).some(c=>c.id===id)",blocked)
    # Completing a prerequisite turns the next section into a live questionnaire.
    page.evaluate("""()=>{
      for(const row of parts[0]){
        state.answers[qkey(row,'e')]="E4";
        state.answers[qkey(row,'c')]="irrelevant";
      }
      list();go(active[0]);
    }""")
    page.click('[data-stage="1"]')
    assert page.locator("#question .choice").first.is_enabled()
    page.keyboard.press("2")
    assert page.evaluate("state.answers[current.id+'.e']")=="E2"
    ctx.close()
    print("Read-only stages, shortcuts, notes, timing, directory, resume, skip rules & unlock OK",flush=True)


def exercise_ui(browser, tmp, errors):
    ctx, page = open_page(browser,"R1",errors)
    page.click("#practice")
    for i in range(4):
        page.locator("#body .choice").first.click()
        page.click("#drill")
    assert page.evaluate("state.practice.length") == 4
    assert page.evaluate("Object.keys(state.answers).length") == 0
    page.click("#finish")
    assert page.locator("#fill").is_visible()
    page.click("#fill")
    assert page.locator(".turn.b").count() == 0
    assert page.locator('[data-stage="4"] .preview').is_visible()
    page.keyboard.press("3")
    page.keyboard.press("2")
    assert "请复核引文" in page.locator(".gate").inner_text()
    assert page.locator('[data-field="v"]').is_visible()
    page.keyboard.press("ArrowUp")
    page.keyboard.press("ArrowUp")
    page.keyboard.press("4")
    page.click('[data-d="c"][data-i="0"]')
    assert "E4" in page.locator(".gate.skip").inner_text()
    assert not page.locator('[data-field="v"]').count()
    page.click('[data-d="e"][data-i="1"]')
    assert page.locator('[data-field="v"]').is_visible()
    page.keyboard.press("1")
    assert "V0" in page.locator(".gate.skip").inner_text()
    page.click('[data-d="v"][data-i="2"]')
    page.click(".notes summary")
    page.fill('textarea[data-note="v"]', "A3 <b>这是我的记录</b>")
    page.click('[data-d="c"][data-i="2"]')
    assert page.locator("#apply").is_visible()
    page.click("#apply")
    assert "irrelevant" in page.locator(".gate.skip").inner_text()
    assert page.evaluate("!state.answers[current.id+'.v']&&!state.notes[current.id+'.v']")
    page.click("#star")
    first = page.locator("#blind").inner_text()[1:]
    draft = download(page, "#backup", tmp/"backup.json")
    assert draft["status"]=="draft" and draft["answers"][first+".v"] is None
    assert draft["skipped"][first+".v"]=="irrelevant"
    assert any(k.endswith(".f") for k in draft["skipped"])
    page.keyboard.press("Enter")
    assert page.locator("#blind").inner_text()[1:] != first
    page.reload()
    page.click("#index")
    page.select_option("#filter","flags")
    page.locator("#jumpList button").first.click()
    assert page.locator("#blind").inner_text()[1:] == first
    assert page.locator(".gate.skip").is_visible()
    for w in [1440,1100,820,390,360]:
        page.set_viewport_size({"width":w,"height":840})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
    page.click("#menu")
    assert page.locator("#restore").is_visible()
    page.set_viewport_size({"width":1366,"height":768})
    page.click('[data-d="c"][data-i="0"]')
    page.set_input_files("#file", tmp/"backup.json")
    page.click("#use")
    assert page.locator(".gate.skip").is_visible()
    page.set_input_files("#file", dict(name="cross.json", mimeType="application/json",
                                      buffer=a.packed({**draft,"role":"R3"})))
    assert "无法恢复" in page.locator("#dialogTitle").inner_text()
    page.click("#close")
    page.set_input_files("#file",dict(name="bad.json",mimeType="application/json",buffer=b"{"))
    page.locator("#modal").wait_for()
    assert "无法恢复" in page.locator("#dialogTitle").inner_text()
    page.click("#close")
    # Degenerate path: every claim gated out. No B material should be visible or required.
    page.evaluate("""()=>{
      state=empty();
      for(const c of D.cards)if(c.stage<4)for(const d of c.dims){
        if(d==="v"||d==="p"&&c.gates.p)continue;
        state.answers[qkey(c,d)]=d==="e"?"E4":D.options[d][0];
      }
      list();go(active[0]);
    }""")
    page.click("#finish")
    page.check("#consent")
    page.click("#confirm")
    assert page.locator("#emptyDone").is_visible()
    page.click("#finish")
    all_skipped=download(page,"#confirm",tmp/"excluded.json")
    assert all(v is None for k,v in all_skipped["answers"].items() if k.endswith((".v",".f")))
    ctx.close()
    print("UI: keyboard, practice, gating, stale answer cleanup, backup, reload, flags, invalid import, mobile OK",flush=True)


def fill_part(page, votes, whole):
    # Fast smoke mode jumps to the last card of each chapter. Full mode clicks every choice.
    page.evaluate("v=>window.testVotes=v", votes)
    for _ in range(100):
        result=page.evaluate("""whole=>{
          for(let n=0;n<60;n++){
            if(!incomplete())return "done";
            if(!whole){
              for(const row of parts[current.stage].slice(0,-1))for(const d of row.dims){
                const k=qkey(row,d);if(testVotes[k]!=null)state.answers[k]=testVotes[k]
              }
              list();go(incomplete());
            }
            const cid=current.id;
            for(const d of current.dims){
              const answer=testVotes[cid+'.'+d];
              if(answer==null)continue;
              const idx=D.options[d].indexOf(answer);
              const b=document.querySelector('[data-d="'+d+'"][data-i="'+idx+'"]');
              if(!b)return {cid,d,answer};
              b.click();
            }
            if(!current.complete)return {cid,missing:current.visible};
            if(!incomplete())return "done";
            $('next').click();
            if(current.id===cid)return {cid,stuck:true};
          }
          return "next";
        }""",whole)
        if result=="done":
            return
        assert result=="next", result
    raise AssertionError("No progress")


def roundtrip(browser, db, tmp, errors, whole):
    files = []
    for role in a.ROLES:
        ctx, page = open_page(browser,role,errors)
        data=simulate(db,role)
        fill_part(page,data["answers"],whole)
        page.click('[data-stage="4"]')
        assert page.evaluate("hidden===undefined")
        assert not page.locator(".turn.b").count()
        assert page.locator("#question .choice").first.is_disabled()
        assert page.locator("#later").is_enabled()
        page.click("#finish")
        assert page.locator("#confirm").is_disabled()
        page.check("#consent")
        page.click("#confirm")
        assert page.locator(".turn.b").count()>0
        assert page.locator('[data-stage="0"]').is_disabled()
        page.set_input_files("#file",dict(name="old.json",mimeType="application/json",
            buffer=a.packed({**data,"status":"draft","lockedAt":None,"finishedAt":None,
                             "skipped":{},"answers":{}})))
        page.locator("#modal").wait_for()
        assert "无法恢复" in page.locator("#dialogTitle").inner_text()
        page.click("#close")
        page.reload()
        assert page.locator(".turn.b").count()>0
        fill_part(page,data["answers"],whole)
        page.click("#finish")
        dest=tmp/(role+".json")
        actual=download(page, "#confirm",dest)
        assert actual["answers"]==data["answers"]
        assert actual["skipped"]==data["skipped"]
        assert actual["status"]=="final"
        assert page.locator("#question .choice").first.is_disabled()
        assert page.locator("#star").is_disabled()
        files.append(dest)
        print(role, len(actual["answers"]), "fields,", len(actual["skipped"]), "explicit nulls. OK",flush=True)
        ctx.close()
    stats=a.aggregate(db,files,tmp/"test_result")
    assert stats["pending"]==0
    assert all(row["Agreement (%)"]==100 for row in stats["table8"]+stats["table9"])
    print("Three browser downloads merged. Archive reproduction OK.",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true",help="click through every live question")
    parser.add_argument("--channel",default="chrome",help="chrome or msedge")
    args=parser.parse_args()
    errors=[]
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
        browser=pw.chromium.launch(channel=args.channel,headless=True)
        exercise_previews(browser,Path(folder),errors)
        exercise_ui(browser,Path(folder),errors)
        roundtrip(browser,a.load_batch(),Path(folder),errors,args.full)
        browser.close()
    assert not errors, errors[:10]


if __name__=="__main__":
    main()
