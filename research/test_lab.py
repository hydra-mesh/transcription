"""Use actual profiler and workers. Test a skipped WebGPU, cancellation, then WASM."""

import sys
import json
import shutil
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(
        executable_path=shutil.which("chromium"), args=["--disable-gpu"]
    )
    page = b.new_page()
    page.set_default_timeout(120000)
    page.on("pageerror", lambda e: print(e, file=sys.stderr))
    page.on(
        "request", lambda r: print(r.url, file=sys.stderr) if ".onnx" in r.url else None
    )
    page.goto(sys.argv[1])
    page.wait_for_function(
        "crossOriginIsolated && !document.querySelector('#go').disabled"
    )
    page.select_option("#target", "webgpu")
    with page.expect_download() as e:
        page.click("#go")
    skipped = json.loads(e.value.path().read_text())
    assert skipped["status"] == "no supported target", skipped.get("status")
    page.select_option("#target", "wasm")
    page.click("#go")
    page.click("#stop")
    page.wait_for_function("!document.querySelector('#go').disabled")
    assert page.inner_text("#status").startswith("cancelled")
    with page.expect_download() as e:
        page.click("#go")
    result = json.loads(e.value.path().read_text())
    print(json.dumps(result, indent=2))
    assert result["rows"] and all(row["backend"] == "wasm" for row in result["rows"])
    assert not any("error" in row for row in result["rows"])
    assert result["elapsedMs"] < 65000
    b.close()
