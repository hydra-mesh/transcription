"""Reproduce the headless CPU screen using a local mirror. No inference server."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import psutil
from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser()
parser.add_argument("engine", choices=["direct", "cpp", "wrapper"])
parser.add_argument("model", choices=["large-v3", "large-v3-turbo"])
parser.add_argument("--threads", choices=[1, 4], type=int, default=1)
parser.add_argument(
    "--synthetic",
    type=Path,
    help="optional directory with dialogue.wav and reference.txt",
)
parser.add_argument(
    "--llm", action="store_true", help="concurrent CPU SmolLM2 generation"
)
parser.add_argument(
    "--reload",
    action="store_true",
    help="load only, terminate, then retry with same browser storage",
)
args = parser.parse_args()
if args.reload and (args.llm or args.synthetic):
    parser.error("reload is a separate startup screen")
if args.engine == "wrapper" and args.model != "large-v3-turbo":
    parser.error("wrapper lacks full model")
manifest = json.loads(Path("docs/models.json").read_text())
root = Path(".replay").resolve()
site = root / "web"
site.mkdir(exist_ok=True, parents=True)
shutil.copytree("site", site, dirs_exist_ok=True)
port = 8011 if args.threads == 4 else 8010
origin = f"http://127.0.0.1:{port}/"
if args.llm:
    shutil.copyfile("research/load.js", site / "load.js")
for key, (size, sha) in manifest.items():
    if key.startswith("HuggingFaceTB"):
        if not args.llm:
            continue
    elif ("turbo" in key) != ("turbo" in args.model) or key.startswith("ggerganov") != (
        args.engine == "cpp"
    ):
        continue
    local = site / "hf" / key
    local.parent.mkdir(exist_ok=True, parents=True)
    if not local.exists() or local.stat().st_size != size:
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "2",
                "https://huggingface.co/" + key,
                "-o",
                local,
            ],
            check=True,
        )
    with local.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Bad model asset {key}")
    if args.engine == "wrapper":
        alias = site / "hf" / key.replace(key.split("/")[3], "main")
        alias.parent.mkdir(exist_ok=True, parents=True)
        if not alias.exists():
            os.link(local, alias)
worker = site / "worker.js"
worker.write_text(worker.read_text().replace("https://huggingface.co/", origin + "hf/"))
wrapper = site / "wrapper.js"
wrapper.write_text(
    wrapper.read_text()
    .replace('remoteHost: "https://huggingface.co/"', 'remoteHost: "' + origin + 'hf/"')
    .replace(
        r"https://cdn.jsdelivr.net/npm/onnxruntime-web@\${Ye.versions.web}/dist/",
        origin,
    )
)


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        if args.threads == 4:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()


if args.synthetic:
    shutil.copyfile(args.synthetic / "dialogue.wav", site / "dialogue.wav")
    reference = (args.synthetic / "reference.txt").read_text().strip()
os.chdir(site)
server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
    page = browser.new_page()
    page.goto(origin)

    def sample():
        while True:
            try:
                rss = sum(
                    c.memory_info().rss
                    for c in psutil.Process().children(recursive=True)
                    if c.name() == "chromium"
                )
                print("rss", rss, flush=True)
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.5)

    threading.Thread(target=sample, daemon=True).start()
    page.evaluate(
        """async ref=>{
      window.w=new Worker('./worker.js',{type:'module'})
      window.ask=d=>new Promise((resolve,reject)=>{
        w.onerror=e=>reject(Error(e.message))
        w.onmessage=e=>{if(!('progress' in e.data))resolve(e.data)}
        w.postMessage(d)})
      window.fixtures=await (await fetch('test.json')).json()
      if(ref)fixtures.push({id:'dialogue',language:'nl-BE',reference:ref})
      window.score=(await import('./score.js')).score
      const ctx=new OfflineAudioContext(1,1,16000)
      for(const f of fixtures) f.pcm=(await ctx.decodeAudioData(await (await fetch(f.id+'.wav')).arrayBuffer())).getChannelData(0)
    }""",
        reference if args.synthetic else None,
    )

    def run(code, arg):
        result = page.evaluate(code, arg)
        print(json.dumps(result), flush=True)
        if "error" in result:
            raise SystemExit(1)

    options = dict(
        engine=args.engine,
        model=args.model,
        device="auto" if args.engine == "wrapper" else "wasm",
        threads=args.threads,
        dtype="q8",
    )
    run("o=>ask(o)", options)
    if args.reload:
        page.evaluate("w.terminate()")
        time.sleep(2)
        page.evaluate("window.w=new Worker('./worker.js',{type:'module'})")
        run("o=>ask(o)", options)
    if args.llm:
        page.evaluate("""()=>new Promise((resolve,reject)=>{
          const llm=window.llm=new Worker('./load.js',{type:'module'})
          llm.onerror=e=>reject(Error(e.message))
          llm.onmessage=({data})=>{
            window.loadState=data
            if(data.error)reject(Error(data.error))
            else resolve(data)
          }
        })""")
    for i in [] if args.reload else [0, 4] + ([8] if args.synthetic else []):
        run(
            """async i=>{
          const {id,language,reference,pcm}=fixtures[i]
          const {value,ms,error}=await ask({pcm,language:language.slice(0,2)})
          return error?{error}:{id,language,seconds:pcm.length/16000,ms,
            ...(i===8?{names:['liora','torven'].filter(x=>value.toLowerCase().match(/[a-z]+/g)?.includes(x)).length,
            switchHit:value.toLowerCase().includes('stealth check')}:{}),...score(reference,value)}
        }""",
            i,
        )
    if args.llm:
        print(
            json.dumps(page.evaluate("()=>{llm.terminate();return loadState}")),
            flush=True,
        )
    page.evaluate("w.terminate()")
    time.sleep(2)
    browser.close()
