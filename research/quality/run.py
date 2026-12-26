"""Offline diagnostic only. Native CPU, not browser qualification."""

import argparse
import json
import time
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import get_window
from scipy.fft import rfft
import onnxruntime as ort
from tokenizers import Tokenizer


def features(pcm):
    # Slaney 128-bin log-mel on fixed 30s input, centered periodic Hann windows.
    padded = np.pad(np.pad(pcm, (0, 480000 - len(pcm))), 200, mode="reflect")
    chunks = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:-1]
    power = np.abs(rfft(chunks * get_window("hann", 400).astype(np.float32))) ** 2
    m = np.linspace(0, 15 + np.log(8) * 27 / np.log(6.4), 130)
    edges = np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    d = np.diff(edges)
    r = edges[:, None] - np.arange(201) * 40
    bank = (
        np.maximum(0, np.minimum(-r[:-2] / d[:-1, None], r[2:] / d[1:, None]))
        * (2 / (edges[2:] - edges[:-2]))[:, None]
    )
    log = np.log10(np.maximum(1e-10, bank.astype(np.float32) @ power.T))
    return ((np.maximum(log, log.max() - 8) + 4) / 4)[None]


def session(path, threads, basic=False, lean=False):
    print("Loading", path, flush=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    if lean:
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.disable_prepacking", "1")
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        if basic
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def timestamp_mask(logits, generated, cfg):
    """Single-window diagnostic. Pair timestamps and compare timestamp mass with peak token."""
    start = cfg["no_timestamps_token_id"] + 1
    logits[start - 1] = -np.inf
    if not generated:
        logits[:start] = -np.inf
        return
    if generated[-1] >= start:
        if len(generated) == 1 or generated[-2] >= start:
            logits[start:] = -np.inf
        else:
            logits[: cfg["eos_token_id"]] = -np.inf
    # Compare in score space. The denominator of the softmax cancels.
    if np.exp(logits[start:] - logits.max()).sum() > np.exp(
        logits[:start].max() - logits.max()
    ):
        logits[:start] = -np.inf


def decode(model, hidden, lang, tokenizer, cfg, prompt="", timestamps=False):
    ids = [
        cfg["decoder_start_token_id"],
        cfg["lang_to_id"]["<|" + lang + "|>"],
        cfg["task_to_id"]["transcribe"],
        cfg["no_timestamps_token_id"],
    ]
    if timestamps:
        ids.pop()
    if prompt:
        ids = (
            [tokenizer.token_to_id("<|startofprev|>")]
            + tokenizer.encode(" " + prompt, add_special_tokens=False).ids
            + ids
        )
    generated = []
    cache = {
        x.name: np.empty((1, 20, 0, 64), np.float32)
        for x in model.get_inputs()
        if x.name.startswith("past_")
    }
    names = [o.name for o in model.get_outputs()]
    for step in range(160):
        values = model.run(
            None,
            dict(
                input_ids=np.array([ids], np.int64),
                encoder_hidden_states=hidden,
                use_cache_branch=np.array([step != 0]),
                **cache,
            ),
        )
        logits = values[0][0, -1]
        assert np.all(np.isfinite(logits))
        logits[cfg["suppress_tokens"]] = -np.inf
        if timestamps:
            timestamp_mask(logits, generated, cfg)
        else:
            logits[cfg["no_timestamps_token_id"] :] = -np.inf
        if step == 0:
            logits[cfg["begin_suppress_tokens"]] = -np.inf
        tok = int(logits.argmax())
        if tok == cfg["eos_token_id"]:
            break
        generated.append(tok)
        ids = [tok]
        for name, val in zip(names[1:], values[1:]):
            if not step or ".decoder." in name:
                cache[name.replace("present.", "past_key_values.")] = val
    return tokenizer.decode(
        [k for k in generated if k < cfg["no_timestamps_token_id"]],
        skip_special_tokens=True,
    ), len(generated)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("encoder", type=Path)
    p.add_argument("decoder", type=Path)
    p.add_argument("--threads", default=3, type=int)
    p.add_argument(
        "--lean",
        action="store_true",
        help="Disable arena, memory patterns and weight prepacking in large diagnostic sessions",
    )
    p.add_argument(
        "--cache-only",
        action="store_true",
        help="Produce hidden states then exit, for memory-constrained systems",
    )
    p.add_argument(
        "--decoder-only",
        action="store_true",
        help="Require cached states from a prior run",
    )
    p.add_argument(
        "--cases",
        default="dialogue nl1 en1 nl2 en2 overlap noise silence nl3 en3 nl4 en4 nl5 en5 nl6 en6 nl7 en7 nl8 en8",
    )
    a = p.parse_args()
    if a.cache_only and a.decoder_only:
        p.error("Choose one stage")
    cfg = json.loads((a.config / "generation_config.json").read_text())
    tokenizer = Tokenizer.from_file(str(a.config / "tokenizer.json"))
    data = json.loads((a.work / "fixtures/corpus.json").read_text())
    keys = a.cases.split()
    ck = "full" if a.config.name.endswith("ONNX") else "turbo"
    out = a.work / (
        ck
        + "-"
        + a.encoder.name.split("_")[-1].split(".")[0]
        + "-"
        + a.decoder.name.split("_")[-1].split(".")[0]
        + ".jsonl"
    )
    existing = (
        {json.loads(row)["case"] for row in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    keys = [k for k in keys if k not in existing]

    def cachepath(key):
        return a.work / (ck + "-" + a.encoder.name + "-" + key.split(":")[0] + ".npy")

    encoder = None
    decoder = None
    for key in keys:
        if key.partition(":")[2] not in ("", "prompt", "ts", "gloss", "gloss-ts"):
            raise ValueError("Unknown decode mode")
        t = time.monotonic()
        name = key.split(":")[0]
        f = cachepath(key)
        if not f.exists():
            if a.decoder_only:
                raise FileNotFoundError(f)
            # Reproduce the original first-pass Turbo Q8 dialogue encoder optimization.
            basic = (
                ck == "turbo" and name == "dialogue" and "quantized" in a.encoder.name
            )
            if encoder is None:
                encoder = session(a.encoder, a.threads, basic, a.lean)
            path = a.work / "fixtures" / (name + ".wav")
            if hashlib.sha256(path.read_bytes()).hexdigest() != data[name]["sha256"]:
                raise ValueError(name)
            rate, pcm = wavfile.read(path)
            assert rate == 16000 and pcm.ndim == 1
            if pcm.dtype == np.int16:
                pcm = pcm.astype(np.float32) / 32768
            if pcm.dtype != np.float32 or not np.isfinite(pcm).all():
                raise ValueError("Invalid fixture samples")
            hidden = encoder.run(None, {"input_features": features(pcm)})[0]
            pending = f.with_suffix(".tmp")
            with pending.open("wb") as stream:
                np.save(stream, hidden)
            pending.replace(f)
            if basic:
                encoder = None
            print("encoded", name, round(time.monotonic() - t, 2), flush=True)
        else:
            hidden = np.load(f)
        if a.cache_only:
            continue
        if decoder is None:
            decoder = session(a.decoder, a.threads, lean=a.lean)
        prompt = "Liora, Torven, stealth check." if key.endswith(":prompt") else ""
        if key.endswith((":gloss", ":gloss-ts")):
            prompt = data[name]["glossary"].strip()
            if (
                not prompt
                or len(tokenizer.encode(" " + prompt, add_special_tokens=False).ids)
                > 220
            ):
                raise ValueError("Invalid glossary length")
        hyp, n = decode(
            decoder,
            hidden,
            data[name]["language"],
            tokenizer,
            cfg,
            prompt,
            key.endswith((":ts", ":gloss-ts")),
        )
        print(key, round(time.monotonic() - t, 1), hyp, flush=True)
        with out.open("a") as log:
            log.write(
                json.dumps(dict(case=key, hyp=hyp, tokens=n), ensure_ascii=False) + "\n"
            )
