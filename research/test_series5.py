"""Test actual series 5 controller, worker and WAVs with tiny fake WebGPU sessions."""

import json
import shutil
import sys
from urllib.request import urlopen
from urllib.parse import urljoin
from playwright.sync_api import sync_playwright

GPU = """
Object.defineProperty(navigator,'gpu',{value:{requestAdapter:async()=>({
  features:new Set(['shader-f16']),limits:{}
})}})
self.GPUQueue=class GPUQueue {submit(){}}
"""
FAKE = """
export const env={backends:{onnx:{wasm:{}}},fetch:async url=>
 new Response(new Uint8Array(url.includes('encoder')?4:5))}
export const LabSession={create:async()=>({})}
export async function pipeline(_,id,opts){
 const level=opts.session_options.graphOptimizationLevel
 if (scenario==='failure' && level==='basic') throw Error('mock allocation failure')
 if (scenario==='stop')return new Promise(()=>{})
 for(const name of ['decoder_model_merged','encoder_model']){
  const res=await env.fetch(env.remoteHost+id+'/resolve/'+opts.revision+'/onnx/'+name+'_fp16.onnx')
  await LabSession.create(new Uint8Array(await res.arrayBuffer()),{})
 }
 let n=0
 return async (pcm,options)=>{
  await new Promise(resolve=>setTimeout(resolve,5))
  new GPUQueue().submit()
  const text=[++n, level, options.language, options.return_timestamps].join(' ')
  return {text,chunks:[{timestamp:[0,pcm.length/16000],text}]}
 }
}
"""


def check(browser, url, source, scenario):
    """Check that a single click exports the correct report, even after errors."""
    page = browser.new_page(service_workers="block")
    page.set_default_timeout(60000)
    page.route("https://huggingface.co/**", lambda r: r.abort())
    page.route(
        "**/fp16-worker.js*",
        lambda r: r.fulfill(content_type="text/javascript", body=GPU + source),
    )
    page.route(
        "**/transformers-fp16.js*",
        lambda r: r.fulfill(
            content_type="text/javascript", body=f"const scenario='{scenario}';" + FAKE
        ),
    )
    downloads = []
    page.on("download", lambda dl: downloads.append(dl))
    page.goto(url)
    with page.expect_download() as save:
        page.click("#start")
        if scenario == "stop":
            page.wait_for_function(
                "document.querySelector('#status').textContent.includes('Transformers')"
            )
            page.click("#stop")
    assert save.value.suggested_filename == "whisper-series-5.json"
    result = json.loads(save.value.path().read_text())
    assert len(downloads) == 1 and result["series"] == 5
    rows = result["attempts"]
    if scenario == "stop":
        assert result["status"] == "stopped" and len(rows) == 1
    else:
        assert len(rows) == 6
        assert result["status"] == (
            "completed" if scenario == "success" else "finished with errors"
        ), rows[0]
        for i, row in enumerate(rows):
            level = ["disabled"] * 4 + ["basic", "all"]
            if i == 4 and scenario == "failure":
                assert row["status"] == "load failed"
                continue
            assert len(row["clips"]) == 4
            for j, c in enumerate(row["clips"]):
                lang = ["nl", "en"][(i % 2 + j) % 2 if i < 4 else j % 2]
                ts = i not in (2, 3)
                assert c["transcript"] == f"{j + 1} {level[i]} {lang} {str(ts).lower()}"
                assert c["reference"] and c["words"] == (53 if lang == "nl" else 55)
                assert c["firstInSession"] == (j == 0) and c["repeat"] == 1 + j // 2
                assert bool(c["segments"]) == ts and c["submissions"] == 1
        page.reload()
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('Previous run')"
        )
        assert json.loads(page.locator("#details").text_content()) == result
    print(scenario, result["status"], sum(len(r["clips"]) for r in rows))
    page.close()


if __name__ == "__main__":
    url = sys.argv[1]
    with urlopen(urljoin(url, "fp16-worker.js?v=5"), timeout=60) as response:
        source = (
            response.read()
            .decode()
            .replace("1274316249", "4")
            .replace("1815335624", "5")
        )
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        for case in ("success", "failure", "stop"):
            check(browser, url, source, case)
        browser.close()
