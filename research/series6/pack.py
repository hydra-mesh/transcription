"""Pack only the matched Dutch CPU run, without model weights or laptop data."""

from pathlib import Path
import json
import hashlib
import sys
import struct

root = Path(sys.argv[1])
dest = Path(__file__).parent
run = json.loads((root / "disabled-false.json").read_text())
assert not run["ts"] and run["level"] == "disabled" and run["pass"] == 1
trace = run.pop("trace")
assert len(trace) == 92 and trace[0]["ids"] == [50258, 50271, 50360, 50364]
assert all(s["pass"] == 1 and len(s["top"]) == 5 for s in trace)
assets = {}
for name, count in [("mel", 128 * 3000), ("hidden", 1500 * 1280), ("logits", 51866)]:
    data = (root / ("disabled-false-1." + name)).read_bytes()
    assert len(data) == count * 4
    if name == "logits":
        logits = struct.unpack("<51866f", data)
        assert all(logits[i] == v for i, v in trace[0]["top"])
    assets[name] = hashlib.sha256(data).hexdigest()
    (dest / (name + ".bin")).write_bytes(data)
run.update(
    trace=trace, assets=assets, revision="3b6257ad5e67aa523c7c07f4fea04d445eecc4a6"
)
(dest / "cpu.json").write_text(
    json.dumps(run, ensure_ascii=False, allow_nan=False) + "\n"
)
