"""Simulate the worker and test the public audio loader and timing events."""

import json
import shutil
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=shutil.which("chromium"))
    page = b.new_page()
    page.set_default_timeout(120000)
    page.add_init_script("""
 window.events=[]
 window.addEventListener('hydra:whisper', e=>events.push(e.detail))
 window.Worker=class {
   terminate(){}
   postMessage(d){
     const data=d.pcm?{value:'mock',ms:200}:{value:{provider:'mock'},ms:5}
     setTimeout(()=>this.onmessage({data}),2)
   }
 }
 """)
    page.goto(sys.argv[1])
    page.select_option("#mode", "paired")
    page.select_option("#model", "large-v3")
    page.select_option("#dtype", "fp16:q4f16")
    page.select_option("#decoding", "plain")

    def run():
        page.click("#start")
        page.wait_for_function(
            "document.querySelector('#status').textContent.startsWith('1/1 completed')"
        )
        with page.expect_download() as e:
            page.click("#save")
        return json.loads(e.value.path().read_text())[-1]

    a = run()
    assert (
        a["dtype"] == dict(encoder_model="fp16", decoder_model_merged="q4f16")
        and a["decoding"] == "plain"
    )
    assert len(a["clips"]) == 16
    assert all(c["seconds"] <= 30 for c in a["clips"])
    page.select_option("#mode", "balanced")
    matched = run()
    assert [r["id"] for r in matched["clips"]] == [r["id"] for r in a["clips"]]
    page.select_option("#mode", "individual")
    page.select_option("#decoding", "segments")
    c = run()
    assert c["decoding"] == "segments"
    assert [s for row in a["clips"] for s in row["id"].split("+")] == [
        x["id"] for x in c["clips"]
    ]
    for field in ["words", "chars", "seconds"]:
        assert round(sum(x[field] for x in a["clips"]), 3) == round(
            sum(x[field] for x in c["clips"]), 3
        )
    events = page.evaluate("events")
    assert (
        len(events) >= len(a["clips"]) + len(c["clips"])
        and events[-1]["phase"] == "completed"
    )
    assert "mock" not in str(events)
    print(
        len(c["clips"]),
        sum(x["words"] for x in c["clips"]),
        sum(x["seconds"] for x in c["clips"]),
        len(events),
    )
    b.close()
