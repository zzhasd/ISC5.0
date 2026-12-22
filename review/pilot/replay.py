"""Replay each model's actual initial ballot through its own offline HTML and compare the download."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright

import answer

HERE = Path(__file__).resolve().parent
BATCH = """()=>{
  for(let i=0;i<40;i++){
    if(!incomplete())return 'done';
    const cid=current.id;
    for(const d of current.dims){
      const k=cid+'.'+d;
      if(!(k in window.votes))throw Error('missing '+k);
      const v=window.votes[k];
      if(v===null)continue;
      const index=D.options[d].indexOf(v);
      const button=document.querySelector('[data-d="'+d+'"][data-i="'+index+'"]');
      if(!button||button.disabled)throw Error('disabled '+k);
      button.click();
    }
    if(!current.complete)throw Error('incomplete '+cid);
    if(!incomplete())return 'done';
    $('next').click();
    if(current.id===cid)throw Error('stuck '+cid);
  }
  return 'next';
}"""


def replay(role):
    values=json.loads((HERE/"answers"/(role+".json")).read_text(encoding="utf-8"))
    errors=[]
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser=pw.chromium.launch(channel="chrome",headless=True)
        ctx=browser.new_context(offline=True,accept_downloads=True)
        page=ctx.new_page()
        page.on("pageerror",lambda x:errors.append(str(x)))
        page.on("request",lambda req:errors.append(req.url) if req.url.startswith("http") else None)
        page.goto((HERE.parent/"问卷"/(role+".html")).as_uri())
        for single in (True,False):
            # Do not send factual labels to the page in the single-sided phase.
            page.evaluate("v=>window.votes=v",{k:v for k,v in values["answers"].items()
                                              if k.endswith(".f") != single})
            for _ in range(100):
                if page.evaluate(BATCH)=="done":
                    break
            else:
                raise ValueError("replay stalled")
            if single:
                assert page.locator(".turn.b").count()==0
                page.click("#finish")
                assert page.locator("#confirm").is_disabled()
                page.check("#consent")
                page.click("#confirm")
                page.reload()
                assert page.locator('[data-stage="0"]').is_disabled()
            else:
                page.click("#finish")
                with page.expect_download() as event:
                    page.click("#confirm")
                file=Path(tmp)/(role+".json")
                event.value.save_as(file)
                exported=json.loads(file.read_text(encoding="utf-8"))
                for k in ["answers","skipped","schema","batch","status","role"]:
                    assert exported[k]==values[k],(role,k)
        assert not errors, errors
        browser.close()
    checks=dict(role=role,batch=values["batch"],answers=len(values["answers"])-len(values["skipped"]),
                skipped=len(values["skipped"]),finished=answer.stamp(),status="OK")
    answer.save(HERE/"checks"/(role+".json"),checks)
    print(checks,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("roles",nargs="*",default=answer.KEYS)
    args=parser.parse_args()
    assert set(args.roles)<=set(answer.KEYS)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(replay,args.roles))
