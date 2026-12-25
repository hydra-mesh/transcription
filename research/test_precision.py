"""Check orchestration only. The clock and both model workers are simulated."""

import json
import shutil
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
    page = browser.new_page()
    page.on("pageerror", lambda e: print(e))
    page.add_init_script("""
      window.active=0
      window.peak=0
      window.Worker=class {
        constructor(url){
          if (url.includes('load.js')){
            let time=0
            performance.now=()=>time+=2500
            let cycles=0
            this.timer=setInterval(()=>this.onmessage({data:{cycles:++cycles}}),5)
          }else{
            window.active++
            window.peak=Math.max(peak,active)
          }
        }
        terminate(){if(this.timer)clearInterval(this.timer);else window.active--}
        postMessage(input){
          if (!input.pcm)this.profile=input
          const o=this.profile
          const ms=o.dtype==='q8'?1000:o.device==='wasm'?22000:5000
          const data=input.pcm?{value:window.words[input.language],ms}:
            o.dtype==='fp16'?{error:'Missing shader-f16'}:
            o.dtype==='q4f16'?{error:'test failure'}:{value:{provider:'mock'},ms:5}
          setTimeout(()=>this.onmessage({data}),12)
        }
      }
    """)
    page.goto(sys.argv[1] + "?series=2")
    page.wait_for_function(
        "crossOriginIsolated && document.querySelector('#start').textContent==='Start series 2'"
    )
    assert page.locator("#queue li").count() == 7
    # Return fixed utterances with nonzero overlap to get through the empty-output guard.
    page.evaluate("""async()=>{
      const m=await (await fetch('test.json')).json()
      window.words={nl:m[0].reference,en:m[4].reference}
    }""")
    with page.expect_download(timeout=90000) as event:
        page.click("#start")
    rows = json.loads(event.value.path().read_text())
    print(page.inner_text("#queue"), page.inner_text("#status"), flush=True)
    assert len(rows) == 9
    assert [r["status"] for r in rows[3:5]] == ["unsupported", "failed"]
    assert [r["device"] for r in rows[-2:]] == ["wasm", "webgpu"]
    assert all(
        len(r["clips"]) == 8 and r["llmCycles"] > 1 and "p95Ms" in r for r in rows[-2:]
    )
    assert page.evaluate("[active,peak]") == [0, 1]
    assert all("reference" not in str(r) for r in rows)
    browser.close()
