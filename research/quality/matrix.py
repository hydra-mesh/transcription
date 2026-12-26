"""Run independent, restartable encoder and decoder passes on the local mirror."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from score import export


def graph(root, config, part, dtype, model):
    if dtype == "q8":
        return config / "onnx" / (part + "_quantized.onnx.ready")
    if dtype not in {"q4f16", "fp16", "q4"}:
        raise ValueError(f"Unknown dtype {dtype}")
    return (root / "q" if model == "turbo" else root) / (part + "_" + dtype + ".onnx")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=["turbo", "full"])
    parser.add_argument(
        "pairs", nargs="+", help="Encoder and decoder types separated by a slash"
    )
    parser.add_argument(
        "--cases", default="dialogue dialogue:prompt nl1 en1 en1-balanced en1:ts"
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--stage", choices=["encode", "decode", "both"], default="both")
    parser.add_argument("--lean", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    work = root / "q"
    config = (
        root
        / "models/onnx-community"
        / (
            "whisper-large-v3-turbo"
            if args.model == "turbo"
            else "whisper-large-v3-ONNX"
        )
    )
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    for pair in args.pairs:
        e, d = pair.split("/")
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("run.py")),
            str(work),
            str(config),
            str(graph(root, config, "encoder_model", e, args.model)),
            str(graph(root, config, "decoder_model_merged", d, args.model)),
            "--threads",
            str(args.threads),
            "--cases",
            args.cases,
        ]
        if args.lean:
            cmd.append("--lean")
        if args.stage != "decode":
            subprocess.run([*cmd, "--cache-only"], check=True, env=env)
        if args.stage != "encode":
            subprocess.run([*cmd, "--decoder-only"], check=True, env=env)
            export(work, work / "probes.json")


if __name__ == "__main__":
    main()
