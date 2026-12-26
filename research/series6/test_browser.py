"""Use real Transformers.js and FLEURS with simulated graph sessions. No GPU score."""

from pathlib import Path
import sys
import shutil
import json
from urllib.request import urlopen
from urllib.parse import urljoin
from playwright.sync_api import sync_playwright

url = sys.argv[1]
metadata = Path(sys.argv[2])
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
 let index=0,pass=0
 return {
 inputNames:enc?['input_features']:['encoder_hidden_states','input_ids','use_cache_branch','past_key_values.0.decoder.key'],
 inputMetadata:enc?[]:[{name:'past_key_values.0.decoder.key',shape:[1,20,0,64],type:'float32'}],
 async run(feed){
  new GPUQueue().submit()
  if(enc)return {last_hidden_state:new ONNX.Tensor('float32',hidden,[1,1500,1280])}
  if(!feed.use_cache_branch.data[0]) {index=0;pass++}
  const values=new Float32Array(51866).fill(-100)
  for(const [id,value] of ref.trace[index].top)values[id]=value
  if(pass<=3 && feed.input_ids.data.toString()!==ref.trace[index].ids.toString())throw Error('wrong forced prefix')
  if(pass===1&&index===2)values[691]=100
  index++
  return {logits:new ONNX.Tensor('float32',values,[1,1,51866]),
   'present.0.decoder.key':new ONNX.Tensor('float32',new Float32Array(index*4),[1,1,index,4])}
 }}
}
"""


def read(name):
    """Read the actual deployed source before injecting mock graph sessions."""
    return urlopen(urljoin(url, name), timeout=60).read().decode()


def fixture(route):
    """Serve pinned metadata from a local model directory, with tiny stand-in weights."""
    name = route.request.url.split("/")[-1]
    if name.endswith(".onnx"):
        route.fulfill(
            body=b"1234" if name.startswith("encoder") else b"12345",
            headers={"Access-Control-Allow-Origin": "*"},
        )
    elif name.endswith(".json") and (metadata / name).exists():
        route.fulfill(
            path=metadata / name, headers={"Access-Control-Allow-Origin": "*"}
        )
    else:
        route.fulfill(status=404, headers={"Access-Control-Allow-Origin": "*"})


worker = (
    read("fp16-worker.js?v=6").replace("1274316249", "4").replace("1815335624", "5")
)
bundle = read("transformers-fp16.js?v=6")
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=shutil.which("chromium"))
    page = b.new_page(service_workers="block")
    page.set_default_timeout(120000)
    page.on("pageerror", lambda e: print(e))
    page.route(
        "**/fp16-worker.js*",
        lambda r: r.fulfill(content_type="text/javascript", body=gpu + worker),
    )
    page.route(
        "**/transformers-fp16.js*",
        lambda r: r.fulfill(content_type="text/javascript", body=bundle + fake),
    )
    page.route("https://huggingface.co/**", fixture)
    page.goto(url)
    with page.expect_download() as save:
        page.click("#start")
    d = json.loads(save.value.path().read_text())
    print(d["status"], d.get("error"), d.get("lastStage"), d.get("mel"))
    assert d["status"] == "completed"
    for k in ["cpuHidden", "fixedMel", "browserMel"]:
        assert len(d[k]["steps"]) == 92 and d[k]["firstDifferentWinner"] == (
            3 if k == "cpuHidden" else None
        )
    assert d["fixedEncoder"]["maxAbs"] == 0 and d["free"]["wordErrors"] == 2
    assert save.value.suggested_filename == "whisper-series-6.json"
    page.reload()
    page.wait_for_function(
        "document.querySelector('#status').textContent.includes('Previous run')"
    )
    assert page.locator("#steps").evaluate("el=>el.value") == 276
    print("verified 276 steps, free text, checkpoint and JSON")
    b.close()
