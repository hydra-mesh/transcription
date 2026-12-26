"""Public aggregate only. Never copy private runner logs or source material into reports."""

import hashlib
import random
from itertools import combinations
import json
import sys
import unicodedata
import re
from pathlib import Path
from collections import Counter


def words(text):
    return "".join(
        k if unicodedata.category(k)[0] in "LMN" else " "
        for k in unicodedata.normalize("NFC", text).lower()
    ).split()


def align(a, b):
    # Deterministic ties: exact match or substitute, delete, insert.
    n, m = len(a), len(b)
    rows = [list(range(m + 1))]
    for i, x in enumerate(a, 1):
        curr = [i]
        prev = rows[-1]
        for j, y in enumerate(b, 1):
            curr.append(min(prev[j - 1] + int(x != y), prev[j] + 1, curr[-1] + 1))
        rows.append(curr)
    ops = []
    while n or m:
        if n and m and rows[n][m] == rows[n - 1][m - 1] + int(a[n - 1] != b[m - 1]):
            n -= 1
            m -= 1
            ops.append("M" if a[n] == b[m] else "S")
        elif n and rows[n][m] == rows[n - 1][m] + 1:
            n -= 1
            ops.append("D")
        else:
            m -= 1
            ops.append("I")
    return "".join(reversed(ops))


def edits(a, b):
    ops = align(a, b)
    return len(ops) - ops.count("M"), ops.count("S"), ops.count("D"), ops.count("I")


def boundaries(reference, key, hyp):
    # Alignment proxies. A matching token need not originate in the correct segment.
    ref = words(reference[key]["reference"])
    trace = align(ref, words(hyp)).replace("I", "")
    matched = []
    edges = 0
    pos = 0
    counts = reference[key].get("sourceWordCounts")
    if counts is None:
        counts = [
            len(words(reference[key + "-" + str(i)]["reference"]))
            for i in range(len(reference[key]["source"]))
        ]
    for i, n in enumerate(counts):
        matched.append(trace[pos : pos + n].count("M"))
        if i:
            edges += trace[pos - 2 : pos + 2].count("D")
        pos += n
    assert pos == len(ref)
    return {"matchesBySource": matched, "deletionsWithinTwoWordsOfJoin": edges}


def adjacent_duplicates(t):
    return Counter(
        (t[i], t[i + 1]) for i in range(len(t) - 3) if t[i : i + 2] == t[i + 2 : i + 4]
    )


def score(ref, hyp):
    a = words(ref)
    b = words(hyp)
    n, s, d, i = edits(a, b)
    ca = "".join(a)
    cb = "".join(b)
    assert n == s + d + i
    return dict(
        words=len(a),
        wordErrors=n,
        substitutions=s,
        deletions=d,
        insertions=i,
        extraRepeatedBigrams=sum(
            (adjacent_duplicates(b) - adjacent_duplicates(a)).values()
        ),
        chars=len(ca),
        charErrors=edits(ca, cb)[0],
        outputWords=len(b),
    )


def vocabulary(data, hyp):
    # Count distinct targets and distractors. Require whole normalized tokens in sequence.
    def terms(k):
        seq = [" ".join(words(raw)) for raw in data.get(k, [])]
        if len(set(seq)) != len(seq) or "" in seq:
            raise ValueError("Invalid vocabulary")
        return set(seq)

    names = terms("names")
    distractors = terms("distractors")
    switches = terms("switches")
    ref = " " + " ".join(words(data["reference"])) + " "
    transcript = " " + " ".join(words(hyp)) + " "
    if any(" " + term + " " not in ref for term in names | switches) or any(
        " " + term + " " in ref for term in distractors
    ):
        raise ValueError("Vocabulary/reference mismatch")

    def hits(pool):
        return sum(" " + term + " " in transcript for term in pool)

    return dict(
        nameCount=len(names),
        namesPresent=hits(names),
        distractorCount=len(distractors),
        falseMentions=hits(distractors),
        switchCount=len(switches),
        switchHits=hits(switches),
    )


# Curated surface forms in Google FLEURS (CC BY 4.0, provenance in docs/quality).
# Fixed before decoding the broader balanced set, after the initial small pilots.
READ_NAMES = {
    "nl3": ["layton", "falklandeilanden"],
    "nl4": ["sint-petersburg"],
    "nl7": ["wales", "rome"],
    "en2": ["chandra shekhar solanki", "bishkek"],
    "en4": ["toginet radio"],
    "en5": ["apia", "samoa", "upolu", "china"],
    "en6": ["perry", "texas", "south carolina"],
    "en7": ["sundarbans", "hong kong"],
    "en8": [
        "princeton university",
        "united states",
        "uppsala university",
        "sweden",
        "geospiza fortes",
        "geospiza conirostris",
    ],
}


def summarize(reference, log):
    results = {}
    for r in log:
        k = r["case"]
        src = k.split(":")[0]
        data = reference[src]
        m = score(data["reference"], r["hyp"])
        m["tokenCapReached"] = r["tokens"] >= 160
        joined = src.removesuffix("-balanced")
        if "sourceWordCounts" in reference[joined] or joined + "-0" in reference:
            m.update(boundaries(reference, joined, r["hyp"]))
        if (
            data.get("split") in {"paired", "gain-control"}
            and "sourceWordCounts" in data
        ):
            targets = READ_NAMES.get(joined, [])
            pool = [
                term
                for k, terms in READ_NAMES.items()
                if k[:2] == joined[:2] and k != joined
                for term in terms
            ]
            metrics = vocabulary(
                dict(reference=data["reference"], names=targets, distractors=pool),
                r["hyp"],
            )
            m.update(
                {key: v for key, v in metrics.items() if not key.startswith("switch")}
            )
        tokens = words(r["hyp"])
        if src in ["dialogue", "overlap", "noise", "silence", "roomnoise"]:
            m["namesPresent"] = sum(x in tokens for x in ("liora", "torven"))
            m["switchPresent"] = bool(re.search(r"\bstealth check\b", " ".join(tokens)))
            m["quietTailHits"] = sum(x in tokens for x in ("brug", "wachten"))
        if any(field in data for field in ("names", "distractors", "switches")):
            m.update(vocabulary(data, r["hyp"]))
        m["nonemptyRawOutput"] = bool(r["hyp"].strip())
        results[k] = m
    return results


def totals(results, keys):
    assert all(k in results for k in keys)
    out = {
        metric: sum(results[k][metric] for k in keys)
        for metric in (
            "words",
            "wordErrors",
            "substitutions",
            "deletions",
            "insertions",
            "extraRepeatedBigrams",
            "chars",
            "charErrors",
        )
    }
    out["wer"] = out["wordErrors"] / out["words"]
    out["cer"] = out["charErrors"] / out["chars"]
    return out


def compare(profiles, core):
    paired = []
    for profile, rows in profiles.items():
        if not all(k in rows for k in core):
            continue
        row = totals(rows, core)
        row["profile"] = profile
        row["macroWer"] = sum(
            rows[k]["wordErrors"] / rows[k]["words"] for k in core
        ) / len(core)
        paired.append(row)
    paired.sort(key=lambda r: r["macroWer"])
    for row in paired:
        row["observedRank"] = 1 + sum(
            other["macroWer"] < row["macroWer"] for other in paired
        )
    return paired


def broad(profiles, draws=10000, first_window=1):
    """Equal language weight. Resample paired windows separately within languages."""
    groups = {
        lang: [f"{lang}{i}-balanced" for i in range(first_window, 9)]
        for lang in ("nl", "en")
    }
    keys = sum(groups.values(), [])
    ready = {}
    for profile, rows in profiles.items():
        if not all(k in rows for k in keys):
            continue
        stats = {lang: totals(rows, subset) for lang, subset in groups.items()}
        for lang, subset in groups.items():
            for metric in (
                "nameCount",
                "namesPresent",
                "distractorCount",
                "falseMentions",
                "deletionsWithinTwoWordsOfJoin",
            ):
                if all(metric in rows[k] for k in subset):
                    stats[lang][metric] = sum(rows[k][metric] for k in subset)
        ready[profile] = dict(
            byLanguage=stats,
            meanLanguageWer=sum(a["wer"] for a in stats.values()) / len(groups),
            pooled=totals(rows, keys),
            tokenCaps=sum(rows[k]["tokenCapReached"] for k in keys),
        )
    ordered = sorted(ready, key=lambda p: ready[p]["meanLanguageWer"])
    for p in ordered:
        ready[p]["observedRank"] = 1 + sum(
            ready[x]["meanLanguageWer"] < ready[p]["meanLanguageWer"] for x in ordered
        )
    pairs = []
    for a, b in combinations(sorted(ready), 2):
        rng = random.Random(7419)
        delta = {}
        counts = {}
        for k in keys:
            x, y = profiles[a][k], profiles[b][k]
            assert x["words"] == y["words"]
            delta[k] = x["wordErrors"] - y["wordErrors"]
            counts[k] = x["words"]
        samples = []
        for _ in range(draws):
            d = 0
            for subset in groups.values():
                draw = rng.choices(subset, k=len(subset))
                d += sum(delta[k] for k in draw) / sum(counts[k] for k in draw)
            samples.append(d / len(groups))
        samples.sort()
        pairs.append(
            dict(
                first=a,
                second=b,
                deltaMeanLanguageWer=ready[a]["meanLanguageWer"]
                - ready[b]["meanLanguageWer"],
                firstWins=sum(v < 0 for v in delta.values()),
                ties=sum(v == 0 for v in delta.values()),
                secondWins=sum(v > 0 for v in delta.values()),
                pairedWindowBootstrapRange95=[
                    samples[int(draws * 0.025)],
                    samples[int(draws * 0.975)],
                ],
            )
        )
    return dict(
        cases=groups,
        byProfile={p: ready[p] for p in ordered},
        comparisons=pairs,
        resamples=draws,
        seed=7419,
    )


def export(work, out):
    reference = json.loads((work / "fixtures/corpus.json").read_text())
    cases = {
        k: {
            field: v[field]
            for field in ("language", "seconds", "source", "split", "sha256")
        }
        for k, v in reference.items()
    }
    for key in cases:
        for field in ("glossary", "reference"):
            if field in reference[key]:
                cases[key][field + "Sha256"] = hashlib.sha256(
                    reference[key][field].encode()
                ).hexdigest()
        if "sourceWordCounts" in reference[key]:
            cases[key]["sourceWordCounts"] = reference[key]["sourceWordCounts"]
        if "originalRms" in reference[key]:
            cases[key]["originalRms"] = reference[key]["originalRms"]
            cases[key]["matchedRms"] = 0.02
    profiles = {}
    for path in sorted(work.glob("*.jsonl")):
        key = path.stem.replace("quantized", "q8")
        log = [json.loads(line) for line in path.read_text().splitlines()]
        rows = summarize(reference, log)
        profiles[key] = rows
    core = ["dialogue", "nl1", "en1"]
    paired = compare(profiles, core)
    level = compare(profiles, ["dialogue", "nl1", "en1-balanced"])
    stamp = compare(profiles, ["dialogue:ts", "nl1:ts", "en1:ts"])
    splits = {}
    for profile, rows in profiles.items():
        by_window = {}
        for joined in ("nl1", "en1", "nl2", "en2"):
            parts = [joined + "-" + str(i) for i in range(3)]
            if joined in rows and all(part in rows for part in parts):
                by_window[joined] = dict(
                    joined=totals(rows, [joined]), split=totals(rows, parts)
                )
        if by_window:
            splits[profile] = by_window
    roleplay = {}
    for profile, rows in profiles.items():
        by_policy = {}
        for suffix in ("", ":gloss", ":ts", ":gloss-ts"):
            caseset = ["gate" + suffix, "cellar" + suffix]
            if not all(k in rows for k in caseset):
                continue
            summary = totals(rows, caseset)
            for metric in (
                "namesPresent",
                "nameCount",
                "falseMentions",
                "distractorCount",
                "switchHits",
                "switchCount",
            ):
                summary[metric] = sum(rows[k][metric] for k in caseset)
            by_policy[suffix.lstrip(":") or "baseline"] = summary
        if by_policy:
            roleplay[profile] = by_policy
    data = {
        "version": "diagnostic-1",
        "runtime": "onnxruntime 1.32.0 CPUExecutionProvider",
        "protocol": "greedy, forced language, no timestamps by default. :prompt uses scripted glossary. :ts enables single-pass segment timestamp masking. :gloss uses shared role-play vocabulary including distractors. :gloss-ts combines both",
        "balancedReadSpeech": broad(profiles),
        "postPilotReadSpeech": broad(profiles, first_window=3),
        "pairedCases": core,
        "ordering": "Descriptive equal-stratum WER on the three paired cases, lower is better. One sample per stratum. No confidence in population ordering.",
        "pairedResults": paired,
        "englishGainControlPairedResults": level,
        "timestampPairedResults": stamp,
        "matchedWindowComparisons": splits,
        "roleplayTwoClipComparisons": roleplay,
        "cases": cases,
        "measurements": profiles,
    }
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
