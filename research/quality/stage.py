"""Fetch the pinned evaluation assets to a local, non-public mirror."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"


def fetch(path, out, size=None, sha=None):
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or (size and out.stat().st_size != size):
        part = out.with_suffix(out.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "https://huggingface.co/" + path,
                "-o",
                part,
            ],
            check=True,
        )
        part.replace(out)
    if sha:
        with out.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Bad checksum {out}")


def stage(root, model, dtypes):
    for locale in ["nl_nl", "en_us"]:
        for source in ["test.tsv", "audio/test.tar.gz"]:
            fetch(
                f"datasets/google/fleurs/resolve/{REV}/data/{locale}/{source}",
                root / (locale + "-" + source.split("/")[-1]),
            )
    manifest = json.loads(Path("docs/models.json").read_text()) | json.loads(
        Path("docs/precision-assets.json").read_text()
    )
    for path, (size, sha) in manifest.items():
        if not path.startswith("onnx-community/") or ("turbo" in path) != (
            model == "turbo"
        ):
            continue
        org, name, _, _, rel = path.split("/", 4)
        dest = root / "models" / org / name / rel
        if rel.startswith("onnx/"):
            if not any(
                rel.endswith("_" + ("quantized" if t == "q8" else t) + ".onnx")
                for t in dtypes
            ):
                continue
            if "quantized" in rel:
                dest = Path(str(dest) + ".ready")
            else:
                dest = (root / "q" if model == "turbo" else root) / dest.name
        fetch(path, dest, size, sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("model", choices=["turbo", "full"])
    p.add_argument("dtypes", nargs="+", choices=["q8", "fp16", "q4f16", "q4"])
    args = p.parse_args()
    stage(args.root, args.model, args.dtypes)
