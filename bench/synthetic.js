// Phase 1 only. Minimal ONNX protobuf writer for local, fixed-shape probes.
// No checkpoint data, tokenizer or speech. All integers below are non-negative.
const bytes = (s) => new TextEncoder().encode(s)
function join(parts) {
  const out = new Uint8Array(parts.reduce((n, x) => n + x.length, 0))
  let i = 0
  for (const p of parts) {
    out.set(p, i)
    i += p.length
  }
  return out
}
function vint(n) {
  if (!Number.isSafeInteger(n) || n < 0) throw Error('Invalid dimension')
  const a = []
  while (n > 127) {
    a.push(128 + (n % 128))
    n = Math.floor(n / 128)
  }
  return Uint8Array.from([...a, n])
}
const num = (i, v) => join([vint(i * 8), vint(v)])
function field(i, b) {
  if (typeof b === 'string') b = bytes(b)
  return join([vint(i * 8 + 2), vint(b.length), b])
}
const fields = (i, vs) => vs.map((v) => field(i, v))
const dims = (shape) => join(shape.map((n) => field(1, num(1, n))))
const product = (xs) => xs.reduce((a, b) => a * b, 1)
export function graph(precision, stage, frames = 1500) {
  const half = ['fp16', 'q4f16'].includes(precision)
  const type = half ? 10 : 1
  let seed = 1741
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed >>> 24
  }
  const nodes = [],
    weights = []
  function constant(name, shape, t = type, values) {
    const count = product(shape)
    const data =
      t === 7
        ? BigInt64Array.from(values, BigInt)
        : t === 10
          ? new Uint16Array(count)
          : t === 1
            ? new Float32Array(count)
            : new Uint8Array(count)
    // Use nonzero, varied periodic tiles to keep generation bounded on slow CPUs.
    const tile = Math.min(count, 65521)
    if (!values)
      for (let i = 0; i < tile; i++) {
        const v = random()
        data[i] =
          t === 10
            ? ((v & 128) << 8) + 0x2000 + ((v & 127) << 3)
            : t === 1
              ? (v - 128) / 8192
              : v
      }
    if (!values)
      for (let i = tile; i < count; i += tile)
        data.set(data.subarray(0, Math.min(tile, count - i)), i)
    if (values && t !== 7) data.set(values)
    weights.push(
      join([
        ...shape.map((v) => num(1, v)),
        num(2, t),
        field(8, name),
        field(9, new Uint8Array(data.buffer)),
      ]),
    )
    return name
  }
  function op(name, inputs, attrs = {}, domain = '', n = 1) {
    const outputs = Array.from(
      { length: n },
      (_, i) => 't' + nodes.length + '_' + i,
    )
    const attributes = Object.entries(attrs).map(([k, v]) =>
      join([
        field(1, k),
        ...(Array.isArray(v)
          ? [num(20, 7), ...v.map((x) => num(8, x))]
          : [num(20, 2), num(3, v)]),
      ]),
    )
    nodes.push(
      join([
        ...fields(1, inputs),
        ...fields(2, outputs),
        field(4, name),
        ...fields(5, attributes),
        field(7, domain),
      ]),
    )
    return n === 1 ? outputs[0] : outputs
  }
  function linear(x, k, n) {
    const id = 'w' + nodes.length
    if (precision === 'q8') {
      const [q, s, z] = op('DynamicQuantizeLinear', [x], {}, '', 3)
      const y = op('MatMulInteger', [
        q,
        constant(id, [k, n], 3),
        z,
        constant(id + 'z', [], 3, [0]),
      ])
      return op('Mul', [
        op('Cast', [y], { to: 1 }),
        op('Mul', [s, constant(id + 's', [], 1, [1 / 8192])]),
      ])
    }
    if (precision.startsWith('q4')) {
      const block_size = 32
      return op(
        'MatMulNBits',
        [
          x,
          constant(id, [n, k / block_size, block_size / 2], 2),
          constant(
            id + 's',
            [(n * k) / block_size],
            type,
            Array((n * k) / block_size).fill(half ? 0x1800 : 1 / 512),
          ),
        ],
        { K: k, N: n, bits: 4, block_size },
        'com.microsoft',
      )
    }
    return op('MatMul', [x, constant(id, [k, n])])
  }
  const enc = stage === 'encoder'
  const m = enc || stage === 'cross' ? frames : 1
  const hidden = 1280
  function reshape(x, shape) {
    return op('Reshape', [
      x,
      constant('d' + nodes.length, [shape.length], 7, shape),
    ])
  }
  function heads(x, keys = false) {
    return op('Transpose', [reshape(x, [m, 20, 64])], {
      perm: keys ? [1, 2, 0] : [1, 0, 2],
    })
  }
  function attention(x, length) {
    const q = heads(linear(x, hidden, hidden))
    let k, v
    if (enc || length === 64) {
      k = heads(linear(x, hidden, hidden), true)
      v = heads(linear(x, hidden, hidden))
      if (length > m) {
        k = op('Concat', [constant('pk', [20, 64, length - m]), k], { axis: 2 })
        v = op('Concat', [constant('pv', [20, length - m, 64]), v], { axis: 1 })
      }
    } else {
      k = constant('ck', [20, 64, length])
      v = constant('cv', [20, length, 64])
    }
    const logits = op('MatMul', [q, k])
    const scaled = op('Mul', [
      logits,
      constant('scale' + nodes.length, [], type, [half ? 0x3000 : 0.125]),
    ])
    const a = op('MatMul', [op('Softmax', [scaled], { axis: 2 }), v])
    return op('Add', [
      x,
      linear(
        reshape(op('Transpose', [a], { perm: [1, 0, 2] }), [m, hidden]),
        hidden,
        hidden,
      ),
    ])
  }
  let y
  if (stage === 'cross') y = linear('x', 1280, 2560)
  else if (stage === 'head') y = linear('x', 1280, 4096)
  else {
    let x = attention('x', enc ? 1500 : 64)
    if (!enc) x = attention(x, 1500)
    const mid = op('Gelu', [linear(x, hidden, 5120)], {}, 'com.microsoft')
    y = op('Add', [x, linear(mid, 5120, hidden)])
  }
  const info = (name, shape) =>
    join([
      field(1, name),
      field(2, field(1, join([num(1, type), field(2, dims(shape))]))),
    ])
  const body = join([
    ...fields(1, nodes),
    field(2, 'synthetic'),
    ...fields(5, weights),
    field(11, info('x', [m, hidden])),
    field(
      12,
      info(y, [m, stage === 'head' ? 4096 : stage === 'cross' ? 2560 : hidden]),
    ),
  ])
  const model = join([
    num(1, 9),
    field(7, body),
    field(8, num(2, 17)),
    field(8, join([field(1, 'com.microsoft'), num(2, 1)])),
  ])
  const input = half
    ? new Uint16Array(m * hidden)
    : new Float32Array(m * hidden)
  for (let i = 0; i < input.length; i++)
    input[i] = half ? 0x3000 + random() : (random() - 128) / 256
  return { model, input, dims: [m, hidden], type: half ? 'float16' : 'float32' }
}
