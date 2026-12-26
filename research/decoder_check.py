"""Headless CPU isolation of a single verified FP16 graph. No microphone or transcript."""

from pathlib import Path
import hashlib
import sys
import shutil
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright

path = Path(sys.argv[1]).resolve()
digest = "3041142b357aa6830e3eea8746caf88fa8960a6966fcdfa3b67f7d592a2e6267"
assert hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == digest


class Server(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/parallel/diagnose.js":
            data = (
                Path("bench/diagnose.js")
                .read_text()
                .replace(
                    "https://huggingface.co/",
                    f"http://127.0.0.1:{self.server.server_port}/",
                )
                .encode()
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def translate_path(self, url):
        if url.endswith("/decoder_model_merged_fp16.onnx"):
            return str(path)
        return super().translate_path(url)

    def log_message(self, *a):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: Server(*a, directory="site"))
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=shutil.which("chromium"))
    p = b.new_page()
    p.on("console", lambda msg: print(msg.text[:500], file=sys.stderr, flush=True))
    p.goto(f"http://127.0.0.1:{server.server_port}/")
    print(json.dumps(dict(browser=b.version, sha256=digest)), flush=True)
    p.expose_function("record", lambda d: print(json.dumps(d), flush=True))
    p.evaluate(
        """([method,optimizations])=>{
 const w=new Worker('./parallel/diagnose.js',{type:'module'})
 w.onerror=e=>record({error:e.message}).then(()=>window.done=true)
 w.onmessage=({data})=>record(data).then(()=>{if(data.done){w.terminate();window.done=true}})
 w.postMessage({backend:'wasm',method,optimizations})
 }""",
        sys.argv[2:4],
    )
    p.wait_for_function("window.done", timeout=900000)
    b.close()
