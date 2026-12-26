"""Audit component RTF against real clips. These are diagnostics, not a calibration fit."""

from pathlib import Path
import json
import sys
from statistics import median


def matched(lab, records):
    opts = records[0]["profile"]
    assert opts["engine"] == "direct"
    choices = [
        r
        for r in lab["rows"]
        if r["backend"] == opts["device"]
        and r["precision"] == opts["dtype"]
        and r["threads"] == opts["threads"]
        and r["status"] == "complete"
    ]
    if len(choices) != 1:
        raise ValueError("Need a complete matching probe")
    stages = choices[0]["stages"]

    def cost(key):
        item = stages[key]
        return median(item["samples"]) * item["scale"]

    layers = 4 if opts["model"].endswith("turbo") else 32
    # Hold the example workload constant at three output steps per second.
    fixed_ms = 32 * cost("encoder") + layers * cost("cross")
    per_token_ms = layers * cost("decoder") + cost("head") * 51866 / 4096
    rows = []
    for r in records[1:]:
        n = round(3 * r["seconds"])
        forecast = fixed_ms + n * per_token_ms
        rows.append(
            dict(
                case=r["key"],
                timestamps=r["timestamps"],
                assumedSteps=n,
                componentRtf=forecast / (1000 * r["seconds"]),
                actualRtf=r["ms"] / (1000 * r["seconds"]),
                relativeError=forecast / r["ms"] - 1,
            )
        )
    return dict(
        note="Illustrative only. Same VM under changing contention. Neither fixed token rate nor scaled layer times are calibrated.",
        fixedMs=fixed_ms,
        perTokenMs=per_token_ms,
        comparisons=rows,
    )


if __name__ == "__main__":
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    result = matched(json.load(open("docs/lab/synthetic-wasm.json")), rows)
    print(json.dumps(result, indent=2))
