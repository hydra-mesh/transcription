"""Post-hoc gain control using known utterance boundaries and offline RMS."""

from pathlib import Path
import math
import hashlib
import json
from array import array
import argparse
import sys
from score import words


def balance(work, source):
    if sys.byteorder != "little":
        raise RuntimeError("Expected little endian WAV samples")
    path = work / "corpus.json"
    c = json.loads(path.read_text())
    rows = {}
    for locale in ("nl_nl", "en_us"):
        for line in (source / (locale + "-test.tsv")).read_text().splitlines():
            r = line.split("\t")
            rows[r[1]] = r
    for key in list(c):
        if c[key]["split"] != "paired":
            continue
        parts = []
        levels = []
        b = (work / (key + ".wav")).read_bytes()
        assert b[50:54] == b"data" and b[20:22] == b"\x03\x00"
        pos = 58
        counts = []
        for name in c[key]["source"]:
            n = int(rows[name][5])
            counts.append(len(words(rows[name][3])))
            a = array("f", b[pos : pos + n * 4])
            pos += n * 4
            rms = math.sqrt(sum(x * x for x in a) / len(a))
            levels.append(rms)
            parts.append(array("f", (x * 0.02 / rms for x in a)))
        joined = sum(parts, array("f"))
        assert max(abs(x) for x in joined) <= 1
        assert len(b) == pos
        assert sum(counts) == len(words(c[key]["reference"]))
        c[key]["sourceWordCounts"] = counts
        new = b[:58] + joined.tobytes()
        old = c.get(key + "-balanced")
        sha = hashlib.sha256(new).hexdigest()
        if old:
            assert sha == old["sha256"]
        (work / (key + "-balanced.wav")).write_bytes(new)
        c[key + "-balanced"] = dict(
            c[key], split="gain-control", originalRms=levels, sha256=sha
        )
        print(key, levels)
    path.write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    balance(args.work, args.source or args.work.parent.parent)
