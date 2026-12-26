"""Aggregate benchmark exports into per-corpus quality tiers. Never score speed."""

import json
import sys
from pathlib import Path
from collections import defaultdict
from fractions import Fraction

groups = defaultdict(lambda: defaultdict(set))
skip = []
ref = (
    "10042455874761876908",
    "1004717084892689357",
    "10152288169439514825",
    "1003119935936341070",
    "10052240106321793346",
    "10197164397713068203",
)
for f in sys.argv[1:]:
    for r in json.loads(Path(f).read_text()):
        dtype = r["dtype"]
        if isinstance(dtype, dict):
            dtype = dtype["encoder_model"] + " → " + dtype["decoder_model_merged"]
        key = (
            r["model"],
            r["engine"],
            r["runtime"],
            r.get("revision"),
            r["device"],
            dtype,
            r["threads"] if r["engine"] == "direct" else None,
        )
        mode = r["mode"]
        if r["status"] != "completed":
            skip.append([*key, mode, r["status"], r.get("reason")])
            continue
        if mode not in ("joined", "split-paced", "joined-paced"):
            raise ValueError(mode)
        seq = r["clips"]
        n = 6 if mode == "split-paced" else 2
        assert len(seq) % n == 0 and len(seq) >= n
        for i in range(0, len(seq), n):
            clips = seq[i : i + n]
            assert tuple("+".join(str(c["id"]) for c in clips).split("+")) == ref
            errors = []
            for lang, words in [("nl", 53), ("en", 55)]:
                rows = [c for c in clips if c["language"] == lang]
                assert sum(c["words"] for c in rows) == words
                errors.append(sum(c["wordErrors"] for c in rows))
            groups[mode][key].add(tuple(errors))


def entry(k):
    return dict(
        zip(
            [
                "checkpoint",
                "engine",
                "runtime",
                "revision",
                "target",
                "precision",
                "requestedThreads",
            ],
            k,
        )
    )


results = {}
for mode, configs in groups.items():

    def loss(pair):
        return (Fraction(pair[0], 53) + Fraction(pair[1], 55)) / 2

    def metric(k):
        return max(map(loss, configs[k]))

    levels = sorted(set(map(metric, configs)))
    results[mode] = [
        dict(
            **entry(k),
            editsNL_EN=sorted(configs[k]),
            macroWER=round(float(metric(k)), 6),
            sampleTier=1 + levels.index(metric(k)),
            validatedTier=None,
        )
        for k in sorted(configs, key=metric)
    ]
print(
    json.dumps(
        dict(
            schema=1,
            scope="diagnostic only; score each window policy separately; split and joined reuse the same speech",
            scoring="worst observed equal-language mean WER across unique outcomes; ties share a sample tier; no speed input",
            corpus="FLEURS test nl_nl + en_us",
            ids=ref,
            words=[53, 55],
            groups=results,
            unscored=[
                dict(**entry(r), mode=r[7], status=r[8], reason=r[9]) for r in skip
            ],
        ),
        indent=2,
        ensure_ascii=False,
    )
)
