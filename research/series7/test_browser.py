"""Headless control-flow test. Only model sessions and GPU hardware are simulated."""

import json, sys, shutil
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urljoin
from playwright.sync_api import sync_playwright

url, metadata = sys.argv[1], Path(sys.argv[2])
gpu = """
Object.defineProperty(navigator,'gpu',{value:{requestAdapter:async()=>({features:new Set(['shader-f16']),limits:{}})}})
self.GPUQueue=class GPUQueue {submit(){}}
"""
fake = """
const realCreate=InferenceSession2.create.bind(InferenceSession2)
InferenceSession2.create=async(buf,opts)=>{
 if(buf.byteLength>5)return realCreate(buf,opts)
 const enc=buf.byteLength===4
 const hidden=new Float32Array(await (await fetch('./hidden.bin')).arrayBuffer())
 const ref=await (await fetch('./cpu.json')).json()
 let index=0
 return {
 inputNames:enc?['input_features']:['encoder_hidden_states','input_ids','use_cache_branch','past_key_values.0.decoder.key'],
 inputMetadata:enc?[]:[{name:'past_key_values.0.decoder.key',shape:[1,20,0,64],type:'float32'}],
 async run(feed){
  new GPUQueue().submit()
  if(enc)return {last_hidden_state:new ONNX.Tensor('float32',hidden,[1,1500,1280])}
  if(!feed.use_cache_branch.data[0])index=0
  const values=new Float32Array(51866).fill(-100)
  values[index++<2?8911:50257]=100
  return {logits:new ONNX.Tensor('float32',values,[1,1,51866]),
   'present.0.decoder.key':new ONNX.Tensor('float32',new Float32Array(index*4),[1,1,index,4])}
 }}
}
"""


def read(name):
    """Read actual site files."""
    return urlopen(urljoin(url, name)).read().decode()


def fixture(route):
    """Intercept weight requests and serve pinned metadata locally."""
    name = route.request.url.split("/")[-1]
    headers = {"Access-Control-Allow-Origin": "*"}
    if name.endswith(".onnx"):
        route.fulfill(
            body=b"1234" if name.startswith("encoder") else b"12345", headers=headers
        )
    elif (metadata / name).is_file():
        route.fulfill(path=metadata / name, headers=headers)
    else:
        route.fulfill(status=404, headers=headers)


worker = (
    read("fp16-worker.js")
    .replace("1274316249", "4")
    .replace("1815335624", "5")
    .replace("369947724", "4")
    .replace("609555323", "5")
)
bundle = read("transformers-fp16.js")
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=shutil.which("chromium"))
    p = b.new_page(service_workers="block")
    p.add_init_script(gpu)
    p.on("pageerror", lambda e: print(e, flush=True))
    p.set_default_timeout(280000)
    p.route(
        "**/fp16-worker.js*",
        lambda r: r.fulfill(content_type="text/javascript", body=gpu + worker),
    )
    p.route(
        "**/transformers-fp16.js*",
        lambda r: r.fulfill(content_type="text/javascript", body=bundle + fake),
    )
    p.route("https://huggingface.co/**", fixture)
    p.goto(url)
    with p.expect_download() as save:
        p.click("#start")
    d = json.loads(save.value.path().read_text())
    print(
        d["status"],
        d.get("error"),
        [(k, g.get("error"), len(g["rows"])) for k, g in d["groups"].items()],
        flush=True,
    )
    assert d["groups"]["trace"]["status"] == d["groups"]["sparse"]["status"] == "failed"
    assert len(d["screen"]) == 8
    assert d["groups"]["baseline"]["rows"]["injected"]["used"]["maxAbs"] == 0
    assert len(d["tuning"]) == 12
    assert all(r["n"] == 8 for r in d["validation"])
    assert save.value.suggested_filename == "whisper-series-7.json"
    p.reload()
    p.wait_for_function(
        "document.querySelector('#status').textContent.includes('Previous run')"
    )
    b.close()
