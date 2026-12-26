"""Feed exact CPU samples through the browser's half conversion and probe reader."""

from playwright.sync_api import sync_playwright
from urllib.request import urlopen
from urllib.parse import urljoin
from pathlib import Path
import sys, shutil, gzip, json, hashlib, base64

url = sys.argv[1]
folder = Path(__file__).parent
manifest = json.loads(gzip.decompress((folder / "patches.bin").read_bytes()))
end = 64
manifest.update(end=end, prefixHash=hashlib.sha256(bytes(end)).hexdigest())
manifest["edits"]["trace"] = base64.b64encode(bytes(end)).decode()
worker = """
Object.defineProperty(navigator,'gpu',{value:{requestAdapter:async()=>({features:new Set(['shader-f16']),limits:{}})}})
self.GPUQueue=class GPUQueue {submit(){}}
""" + urlopen(urljoin(url, "fp16-worker.js")).read().decode().replace(
    "1274316249", str(end)
)
ort = """
export const env={wasm:{}}
export class Tensor {}
export const InferenceSession={create:async()=>({async run(){
 const ref=new Uint16Array(await (await fetch('./samples.bin')).arrayBuffer())
 const result={last_hidden_state:{data:new Float32Array(await (await fetch('./hidden.bin')).arrayBuffer())}}
 const names=REPLACE_NAMES
 for(const [i,n] of names.entries()){
   const data=new Uint16Array(i<2?3840000:1920000)
   for(let j=0;j<4096;j++)data[(j*104729+31)%data.length]=ref[i*4096+j]
   result[n]={data,type:'float16'}
 }
 new GPUQueue().submit()
 return result
}})}
""".replace("REPLACE_NAMES", json.dumps(manifest["names"]))
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=shutil.which("chromium"))
    p = b.new_page(service_workers="block")
    p.route(
        "**/fp16-worker.js*",
        lambda r: r.fulfill(content_type="text/javascript", body=worker),
    )
    p.route(
        "**/ort.webgpu.min.mjs",
        lambda r: r.fulfill(content_type="text/javascript", body=ort),
    )
    p.route(
        "**/patches.bin",
        lambda r: r.fulfill(body=gzip.compress(json.dumps(manifest).encode())),
    )
    p.route(
        "https://huggingface.co/**",
        lambda r: r.fulfill(
            body=bytes(end), headers={"Access-Control-Allow-Origin": "*"}
        ),
    )
    p.goto(url)
    d = p.evaluate("""()=>new Promise((resolve,reject)=>{
    const w=new Worker('./sweep-worker.js',{type:'module'})
    w.onmessage=({data})=>{if(data.done)resolve(data)}
    w.onerror=e=>reject(Error(e.message))
    w.postMessage({recipe:{},patch:'trace'})
    setTimeout(()=>reject(Error('timeout')),60000)
    })""")
    assert "error" not in d, d.get("error")
    layers = d["value"]["layers"]
    assert len(layers) == 69 and all(
        x["invalid"] == 0 and x["rmse"] == 0 for x in layers
    )
    assert d["value"]["final"]["maxAbs"] == 0
    print("69 exact samples sets and 1,920,000 final values matched")
    b.close()
