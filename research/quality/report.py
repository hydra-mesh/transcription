"""Generate the phase 1 read speech table from the aggregate metrics only."""

import json
from pathlib import Path
from statistics import mean

root = Path("docs/quality")
data = json.loads((root / "probes.json").read_text())
broad = data["balancedReadSpeech"]
profiles = broad["byProfile"]


def label(key):
    model, e, d = key.split("-")
    return (
        ("Large V3" if model == "full" else "Turbo")
        + " "
        + e.upper()
        + (" → " + d.upper() if e != d else "")
    )


def restricted(key):
    rates = []
    for group in broad["cases"].values():
        obs = [data["measurements"][key][k] for k in group[2:]]
        rates.append(sum(x["wordErrors"] for x in obs) / sum(x["words"] for x in obs))
    return mean(rates)


s = """# Paired quality index · phase 1

[Protocol and reproduction](README.md) · [Raw counts and paired intervals](probes.json) · [Browser results](../BENCHMARK-REPORT.md)

These native Linux CPU measurements isolate model differences using the same offline gain control and greedy decoding. They do not measure throughput or validate a browser path. The unit of comparison is the same 16 windows from 42 recordings. NL and EN contribute equally. Lower WER is better. The final column excludes the first two windows of each language as a sensitivity check on the choice of examples. It is a subset, not independent validation.

| Observed rank | Model and precision | NL WER | EN WER | Mean WER | Edits / 972 | Vocabulary / 23 | Deletions near joins | Mean on 12 windows |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
"""
for k, r in profiles.items():
    lang = r["byLanguage"]
    names = sum(a["namesPresent"] for a in lang.values())
    joins = sum(a["deletionsWithinTwoWordsOfJoin"] for a in lang.values())
    s += f"| {r['observedRank']} | {label(k)} | {lang['nl']['wer']:.2%} | {lang['en']['wer']:.2%} | {r['meanLanguageWer']:.2%} | {r['pooled']['wordErrors']} | {names} | {joins} | {restricted(k):.2%} |\n"
s += """
## Uncertainty

Each comparison gives the mean WER difference in percentage points, first minus second. Negative favors the first. The central 95% resampling range uses paired windows within each language. These exploratory intervals are unadjusted for multiple comparisons, and speakers may recur. Treat small rank differences cautiously.

| First | Second | Difference | Lower | Upper | Wins / ties / losses for first |
|---|---|---:|---:|---:|---:|
"""
for c in broad["comparisons"]:
    lo, hi = c["pairedWindowBootstrapRange95"]
    s += f"| {label(c['first'])} | {label(c['second'])} | {100 * c['deltaMeanLanguageWer']:+.2f} | {lo * 100:+.2f} | {hi * 100:+.2f} | {c['firstWins']} / {c['ties']} / {c['secondWins']} |\n"
s += """
## Synthetic Belgian Dutch role-play

Two scenes with 122 scripted words, four fictional names and three English phrases. Each arrow compares no glossary with the same shared glossary. The distractors are names absent from that scene. Keep these diagnostic results separate from read speech.

| Profile | Edits | Exact names / 4 | Phrases / 3 | Distractors / 8 |
|---|---:|---:|---:|---:|
"""
for k, v in data["roleplayTwoClipComparisons"].items():
    values = [
        f"{v['baseline'][m]} → {v['gloss'][m]}"
        for m in ["wordErrors", "namesPresent", "switchHits", "falseMentions"]
    ]
    s += "| " + label(k) + " | " + " | ".join(values) + " |\n"
s += "\nRegenerate from the repository root with `python research/quality/report.py`.\n"
(root / "INDEX.md").write_text(s)
