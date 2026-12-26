"""Re-run matched speech on the actual pinned browser pipeline with a local asset mirror."""

import json
import shutil
import sys
import threading
import hashlib
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright

base = Path(sys.argv[1]).resolve()
model, precision = sys.argv[2:4]
folder = "whisper-" + model + ("" if model.endswith("turbo") else "-ONNX")
manifest = json.load(open("docs/models.json")) | json.load(
    open("docs/precision-assets.json")
)


class Server(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        path = path.split("?")[0]
        if path.startswith("/hf/"):
            key = path[4:]
            if "/resolve/main/" in key:
                key = next(
                    (k for k in manifest if k.replace(k.split("/")[3], "main") == key),
                    key,
                )
            if key not in manifest:
                return "/missing"
            p = base / "models/onnx-community" / folder / key.split("/", 4)[4]
            if key.endswith(".onnx"):
                p = (
                    Path(str(p) + ".ready")
                    if "quantized" in key
                    else (base / "q" if model.endswith("turbo") else base) / p.name
                )
            return str(p)
        return super().translate_path(path)

    def do_GET(self):
        if self.path == "/worker.js":
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.end_headers()
            self.wfile.write(src.encode())
            return
        if self.path in ["/" + k + ".wav" for k in corpus]:
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.end_headers()
            self.wfile.write((clips / self.path[1:]).read_bytes())
            return
        super().do_GET()

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()


server = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: Server(*a, directory="site"))
threading.Thread(target=server.serve_forever, daemon=True).start()
clips = base / "q/fixtures"
corpus = json.loads((clips / "corpus.json").read_text())
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=shutil.which("chromium"))
    page = b.new_page()
    src = (
        Path("bench/worker.js")
        .read_text()
        .replace(
            "https://huggingface.co/", f"http://127.0.0.1:{server.server_port}/hf/"
        )
        .replace(
            "return_timestamps: decoding !== 'plain'",
            "return_timestamps: self.timestamps",
        )
        .replace(
            "const start = performance.now()",
            "self.timestamps=data.timestamps; const start = performance.now()",
        )
    )
    assert (
        "return_timestamps: self.timestamps" in src
        and "self.timestamps=data.timestamps" in src
    )
    page.goto(f"http://127.0.0.1:{server.server_port}/")
    page.evaluate("""async()=>{
  window.score=(await import('./score.js')).score
  const w=new Worker('./worker.js',{type:'module'})
  window.ask=d=>new Promise((resolve,reject)=>{
    w.onerror=e=>reject(Error(e.message))
    w.onmessage=e=>{if(!('progress' in e.data))resolve(e.data)}
    w.postMessage(d)})
 }""")
    opts = dict(engine="direct", device="wasm", threads=1, model=model, dtype=precision)
    info = page.evaluate("d=>ask(d)", opts)
    print(json.dumps(dict(profile=opts, browser=b.version, load=info)), flush=True)
    if "error" in info:
        sys.exit(1)
    for key in sys.argv[4:]:
        item = corpus[key]
        f = clips / (key + ".wav")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == item["sha256"]
        for ts in [False, True]:
            r = page.evaluate(
                """async ([key,language,reference,timestamps])=>{
    const audio=await (await fetch(key+'.wav')).arrayBuffer()
    const pcm=(await new OfflineAudioContext(1,1,16000).decodeAudioData(audio)).getChannelData(0)
    const {value,error,ms}=await ask({pcm,language,timestamps})
    if(error) throw Error(error)
    return {key,language,timestamps,seconds:pcm.length/16000,ms,...score(reference,value),names:['liora','torven'].filter(n=>value.toLowerCase().match(/[\u005cp{L}]+/gu)?.includes(n)).length}
   }""",
                [key, item["language"], item["reference"], ts],
            )
            print(json.dumps(r), flush=True)
    b.close()
