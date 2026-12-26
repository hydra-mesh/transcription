"""Exercise series 4 with real audio and simulated worker responses. No weight downloads."""

import json
import shutil
import sys
from playwright.sync_api import sync_playwright


def run(browser, url, scenario):
    """Check loading order, cancellation, recovery and the single diagnostic export."""
    page = browser.new_page(service_workers="block")
    page.set_default_timeout(60000)
    page.route("https://huggingface.co/**", lambda route: route.abort())
    if scenario == "unsupported":
        # The real worker must stop before any model download.
        page.route(
            "**/fp16-worker.js",
            lambda route: route.fulfill(
                content_type="text/javascript",
                body="Object.defineProperty(navigator,'gpu',{value:null});"
                + route.fetch().text(),
            ),
        )
    else:
        page.route(
            "**/fp16-worker.js",
            lambda route: route.fulfill(
                content_type="text/javascript",
                body=f"const scenario='{scenario}';"
                + """
self.onmessage=({data})=>{
 if(data.pcm){
   postMessage({value:'example',ms:100,submissions:scenario==='no-gpu'?0:5})
   return
 }
 postMessage({progress:'loading',stage:'compile'})
 if(scenario==='stall')return
 if(scenario==='fail'||(scenario==='retry'&&data.order==='decoder-first')){
   postMessage({error:'allocation',stage:'compile'})
 }else postMessage({value:data,ms:10})
}
""",
            ),
        )
        page.route(
            "**/diagnose.js",
            lambda route: route.fulfill(
                content_type="text/javascript",
                body="onmessage=()=>postMessage({done:true,stage:'released'})",
            ),
        )
    page.goto(url)
    assert not page.locator("#save").is_enabled()
    page.click("#start")
    if scenario == "stall":
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('loading')"
        )
        page.reload()
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('interrupted')"
        )
        page.click("#start")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('loading')"
        )
        page.click("#stop")
    page.wait_for_function("!document.querySelector('#start').disabled")
    with page.expect_download() as save:
        page.click("#save")
    result = json.loads(save.value.path().read_text())
    rows = result["attempts"]
    expected = {
        "fail": "decoder loaded only",
        "unsupported": "unsupported",
        "stall": "stopped",
        "no-gpu": "inference failed",
    }
    assert result["status"] == expected.get(scenario, "completed"), result
    count = {"fail": 3, "retry": 2}.get(scenario, 1)
    assert [r["order"] for r in rows] == [
        "decoder-first",
        "encoder-first",
        "decoder-only",
    ][:count]
    if result["status"] == "completed":
        assert rows[-1]["load"]["value"]["optimizations"] == "disabled"
        assert [(c["language"], c["words"]) for c in rows[-1]["clips"]] == [
            ("nl", 53),
            ("en", 55),
        ]
    print(scenario, result["status"])
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        for case in ("unsupported", "success", "retry", "fail", "no-gpu", "stall"):
            run(browser, sys.argv[1], case)
        browser.close()
