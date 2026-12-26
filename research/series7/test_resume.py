"""Check interrupted runs and all adaptive branches with a simulated worker."""

from playwright.sync_api import sync_playwright
import json, sys, shutil

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=shutil.which("chromium"))
    p = b.new_page(service_workers="block")
    p.add_init_script("""
 Object.defineProperty(navigator,'gpu',{value:{requestAdapter:async()=>({features:new Set(['shader-f16']),limits:{}})}})
 window.Worker=class {
 postMessage(m){
 const v=m.clip?{wer:m.overrides.segmentTimestamps?0.1:0.2,words:10,wordErrors:1,seconds:10,ms:1000}:{layers:m.patch==='trace'?[{cosine:0.8,name:'/conv1'}]:null}
 setTimeout(()=>this.onmessage?.({data:{done:true,value:v}}),15)
 }
 terminate(){}
 }
 """)
    p.route(
        "https://huggingface.co/**",
        lambda r: r.fulfill(body="test", headers={"Access-Control-Allow-Origin": "*"}),
    )
    p.set_default_timeout(120000)
    p.on("pageerror", lambda e: print(e, flush=True))
    p.goto(sys.argv[1])
    p.click("#start")
    p.wait_for_function("document.querySelector('#rows').children.length>=3")
    with p.expect_download() as save:
        p.click("#stop")
    result = json.loads(save.value.path().read_text())
    assert result["status"] == "stopped"
    p.reload()
    with p.expect_download() as save:
        p.click("#resume")
    result = json.loads(save.value.path().read_text())
    print(
        result["status"],
        len(result["screen"]),
        len(result["validation"]),
        result["unattempted"],
    )
    assert (
        result["status"] == "completed"
        and len(result["screen"]) == 13
        and len(result["validation"]) == 8
        and not result["unattempted"]
    )
    assert all(x["n"] == 8 for x in result["validation"])
