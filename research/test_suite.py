"""Browser orchestration test. Stub only the inference worker, never report ASR metrics."""

import json
import shutil
import sys
from playwright.sync_api import sync_playwright

url = sys.argv[1]
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
    page = browser.new_page()
    page.on("pageerror", lambda e: print(e))
    page.add_init_script("""
      window.historyOfWorkers=[]
      window.Worker=class {
        constructor(){historyOfWorkers.push('start')}
        terminate(){historyOfWorkers.push('stop')}
        postMessage(input){
          if(window.stall)return
          const data=input.pcm?{value:'mock output',ms:5}:
            input.threads===6?{error:'test failure'}:
            input.device==='webgpu'?{error:'No non-fallback WebGPU adapter'}:
            {value:{provider:'mock'},ms:5}
          setTimeout(()=>this.onmessage({data}),10)
        }
      }
    """)
    page.goto(url)
    page.wait_for_function(
        "crossOriginIsolated && document.querySelector('#start').textContent==='Start 5 tests'"
    )
    assert page.locator("#queue li").count() == 5
    with page.expect_download(timeout=60000) as event:
        page.click("#start")
    rows = json.loads(event.value.path().read_text())
    assert [(r["model"], r["device"], r["threads"], r["dtype"]) for r in rows] == [
        ("large-v3-turbo", "wasm", 8, "q8"),
        ("large-v3-turbo", "wasm", 6, "q8"),
        ("large-v3", "wasm", 4, "q8"),
        ("large-v3", "wasm", 8, "q8"),
        ("large-v3-turbo", "webgpu", 4, "q4"),
    ]
    assert [r["status"] for r in rows] == [
        "completed",
        "failed",
        "completed",
        "completed",
        "unsupported",
    ]
    assert [c["seconds"] for c in rows[0]["clips"]] == [20.52, 25.08]
    assert all(r["mode"] == "joined" and r["engine"] == "direct" for r in rows)
    assert "mock output" not in json.dumps(rows)
    assert page.evaluate("historyOfWorkers") == ["start", "stop"] * 5
    with page.expect_download() as manual:
        page.click("#save")
    assert json.loads(manual.value.path().read_text()) == rows
    print(page.inner_text("#status"), flush=True)
    page.evaluate("window.stall=true")
    page.click("#start")
    page.wait_for_function("historyOfWorkers.length===11")
    page.click("#cancel")
    page.wait_for_timeout(1200)
    assert page.evaluate("historyOfWorkers") == ["start", "stop"] * 6
    with page.expect_download() as partial:
        page.click("#save")
    assert [r["status"] for r in json.loads(partial.value.path().read_text())] == [
        "cancelled"
    ]
    page.select_option("#plan", "single")
    page.evaluate("window.stall=false")
    page.click("#start")
    page.wait_for_function(
        "document.querySelector('#status').textContent.startsWith('1/1 completed')"
    )
    print("Cancel, export and single mode passed")
    browser.close()
