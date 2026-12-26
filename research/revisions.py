"""Audit upstream immutable exports without fetching weight bodies."""

import json
from urllib.request import urlopen
from hashlib import sha256
from pathlib import Path

base = "https://huggingface.co/"
repo = "onnx-community/whisper-large-v3-turbo"
tips = [
    "360ebcde2559d60bb474678be3c1de9ef347d01a",
    *[
        "2f3ff544dec10f61ab7bcc7ba538766300ab5f91",
        "2782fd2056a95fc7290f367e608d3da49e2e804a",
    ],
]


def read(path):
    with urlopen(base + path, timeout=60) as f:
        return f.read()


observed = {}
for tip in tips:
    folder = repo + "/tree/" + tip + "/onnx"
    files = json.loads(read("api/models/" + folder))
    graphs = {
        r["path"]: r["lfs"]["oid"]
        for r in files
        if r.get("lfs")
        and r["path"].startswith(("onnx/encoder_model", "onnx/decoder_model_merged"))
    }
    configs = {
        k: json.loads(read(repo + "/resolve/" + tip + "/" + k + ".json"))
        for k in (
            "config",
            "generation_config",
            "preprocessor_config",
            "tokenizer_config",
            "tokenizer",
        )
    }
    observed[tip] = dict(
        weights=graphs,
        config={
            k: sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            for k, v in configs.items()
        },
        runtimeConfig=configs["config"].pop("transformers.js_config", None),
        baseConfigHash=sha256(
            json.dumps(configs["config"], sort_keys=True).encode()
        ).hexdigest(),
    )
Path("docs/lab/revisions.json").write_text(json.dumps(observed, indent=2) + "\n")
