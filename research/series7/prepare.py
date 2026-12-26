"""Generate small graph edits for one pinned export without copying any weights."""

from pathlib import Path
import gzip, base64, json, sys, hashlib
import onnx as o
from google.protobuf.internal.encoder import _VarintBytes as varint
from google.protobuf.internal.decoder import _DecodeVarint as number

root = Path(__file__).parent
raw = Path(sys.argv[1]).read_bytes()
assert len(raw) == 1274316249 and raw[18] == 58
size, start = number(raw, 19)
model = o.load_from_string(raw)
g = model.graph
types = {v.name: v for v in g.value_info}


def field(key, value):
    """Serialize a single length-delimited GraphProto field."""
    data = value.SerializeToString()
    return varint(key * 8 + 2) + varint(len(data)) + data


original = b"".join(field(1, n) for n in g.node)
assert raw[start : start + len(original)] == original
taps = [1, 6, 7, 12, 14] + [15 + 48 * i + j for i in range(32) for j in (28, 47)]
names = [g.node[i].output[0] for i in taps]
assert all(types[n].type.tensor_type.elem_type == 10 for n in names)
edits = {}


def edit(key, body):
    """Replace the node prefix, keeping all tensor initializers in place."""
    data = varint(size + len(body) - len(original)) + body
    edits[key] = base64.b64encode(data).decode()
    if key == "trace":
        with open(sys.argv[2], "wb") as f:
            f.write(raw[:19])
            f.write(data)
            f.write(memoryview(raw)[start + len(original) :])


for key, outputs in [("trace", names), ("sparse", names[4::8])]:
    edit(key, original + b"".join(field(12, types[n]) for n in outputs))


def promote(i, n):
    """Wrap one operation in float32 casts while preserving its original output type."""
    node = o.NodeProto()
    node.CopyFrom(n)
    prefix = "hydra_" + str(i) + "_"
    for k, arg in enumerate(n.input):
        name = prefix + str(k)
        yield o.helper.make_node("Cast", [arg], [name], to=1)
        node.input[k] = name
    node.output[0] = prefix + "output"
    yield node
    yield o.helper.make_node("Cast", node.output, n.output, to=10)


for key, ops in [
    ("conv", ["Conv"]),
    ("mean", ["ReduceMean"]),
    ("softmax", ["Softmax"]),
    ("attention", ["Softmax", "MatMul"]),
    ("combined", ["Conv", "ReduceMean", "Softmax", "MatMul"]),
]:
    body = bytearray()
    for i, n in enumerate(g.node):
        selected = n.op_type in ops and (
            n.op_type != "MatMul" or "/self_attn/MatMul" in n.name
        )
        for node in promote(i, n) if selected else [n]:
            body.extend(field(1, node))
    edit(key, bytes(body))
(root / "patches.bin").write_bytes(
    gzip.compress(
        (
            json.dumps(
                dict(
                    names=names,
                    end=start + len(original),
                    prefixHash=hashlib.sha256(raw[: start + len(original)]).hexdigest(),
                    edits=edits,
                ),
                indent=1,
            )
            + "\n"
        ).encode(),
        mtime=0,
    )
)
