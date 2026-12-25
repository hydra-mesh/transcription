"""Simulate hardware and pipeline, exercise real workers, audio, scoring and export."""

import json
import shutil
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
    page = browser.new_page(service_workers="block")
    page.on("pageerror", lambda e: print(e))
    page.add_init_script("let now=0; performance.now=()=>now+=2000")
    prefix = """
    class GPUQueue {submit(){}}
    Object.defineProperty(navigator,'gpu',{value:{requestAdapter:async()=>({
      features:new Set(['shader-f16']),limits:{},info:{}
    })}})
    globalThis.GPUQueue=GPUQueue
    Object.defineProperty(navigator,'ml',{value:{createContext:async({deviceType})=>{
        if(deviceType==='npu')throw Error('missing')
        return {deviceType, dispatch(){}}
    }}})
    """

    def worker(route):
        response = route.fetch()
        route.fulfill(response=response, body=prefix + response.text())

    page.route("**/parallel/worker.js*", worker)
    page.route(
        "**/transformers.min.js",
        lambda route: route.fulfill(
            content_type="text/javascript",
            body="""
        export const env={backends:{onnx:{wasm:{}}},cacheKey:'mock'}
        export async function pipeline(task,id,{device,dtype,session_options}){
          if(typeof dtype==='object' && !dtype.decoder_model_merged) throw Error()
          return async()=>{
            if(device==='webgpu')new GPUQueue().submit()
            if(device==='webnn-gpu')session_options.executionProviders[0].context.dispatch()
            return {text:'mock transcript'}
          }
        }
        """,
        ),
    )
    page.goto(sys.argv[1] + "?series=3&attempted=1")
    page.wait_for_function(
        "document.querySelector('#start').textContent==='Start series 3'"
    )
    assert page.locator("#queue li").count() == 16
    with page.expect_download(timeout=90000) as event:
        page.click("#start")
    assert event.value.suggested_filename == "whisper-series-3.json"
    rows = json.loads(event.value.path().read_text())
    print(page.inner_text("#queue"), page.inner_text("#status"), flush=True)
    assert len(rows) == 16
    assert all(r["status"] == "completed" for r in rows[:12])
    for a, b in zip(rows[:6], rows[6:12]):
        assert a["dtype"] == b["dtype"]
        assert [c["seconds"] for c in a["clips"]] == [20.52, 25.08]
        assert [c["seconds"] for c in b["clips"]] == [
            6.48,
            4.38,
            9.66,
            10.56,
            8.76,
            5.76,
        ]
        assert b["p95Ms"] == b["maxLagMs"]
    assert [r["status"] for r in rows[12:]] == [
        "unsupported",
        "completed",
        "failed",
        "untested",
    ]
    assert rows[13]["webnn"]["dispatches"] == 2
    assert "mock transcript" not in str(rows)
    browser.close()
