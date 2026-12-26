import { load, pipe, submissions, revision, stage } from './fp16-worker.js?v=7'
import { score } from '../score.js'

/** Hash the bytes, including all float32 mantissa bits. */
async function hash(buffer) {
  return Array.from(
    new Uint8Array(await crypto.subtle.digest('SHA-256', buffer)),
    (b) => b.toString(16).padStart(2, '0'),
  ).join('')
}

/** Reject partial or stale CPU tensors before comparing anything. */
async function tensor(name, length, assets) {
  const response = await fetch('./' + name + '.bin')
  const buffer = await response.arrayBuffer()
  if (
    !response.ok ||
    buffer.byteLength !== length * 4 ||
    (await hash(buffer)) !== assets[name]
  )
    throw Error('Invalid CPU reference: ' + name)
  const values = new Float32Array(buffer)
  if (!values.every(Number.isFinite)) throw Error('Nonfinite reference')
  return values
}

/** Report both scale-sensitive and directional differences. Count invalid values separately. */
export function difference(actual, expected) {
  if (actual.length !== expected.length) throw Error('Unexpected tensor size')
  let aa = 0,
    bb = 0,
    ab = 0,
    total = 0,
    maxAbs = 0,
    maxIndex = null,
    squared = 0,
    invalid = 0
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i],
      b = expected[i]
    if (!Number.isFinite(a)) {
      invalid++
      continue
    }
    const d = Math.abs(a - b)
    if (d > maxAbs) {
      maxAbs = d
      maxIndex = i
    }
    total += d
    squared += d * d
    aa += a * a
    bb += b * b
    ab += a * b
  }
  const n = actual.length - invalid
  return {
    length: actual.length,
    invalid,
    maxAbs: n ? maxAbs : null,
    maxIndex,
    meanAbs: n ? total / n : null,
    rmse: n ? Math.sqrt(squared / n) : null,
    cosine: aa && bb ? ab / Math.sqrt(aa * bb) : null,
  }
}

/** Compare unmasked logits before generation rules. Raw winners need not be emitted tokens. */
export function compare(values, step) {
  const top = []
  let invalid = 0
  for (let i = 0; i < values.length; i++) {
    const v = values[i]
    if (!Number.isFinite(v)) {
      invalid++
      continue
    }
    if (top.length < 5 || v > top[4][1]) {
      top.push([i, v])
      top.sort((a, b) => b[1] - a[1])
      if (top.length > 5) top.pop()
    }
  }
  const id = step.top[0][0]
  return {
    input: step.ids,
    cpuTop: step.top,
    gpuTop: top,
    invalid,
    gpuAtCpuTop: step.top.map(([i]) => values[i]),
    sameWinner: invalid ? null : id === top[0]?.[0],
  }
}

/** Check shape and storage before reading the model's real output. */
function data(t, dims) {
  if (t.type !== 'float32' || t.dims.join() !== dims.join())
    throw Error('Unexpected tensor ' + t.type + ' ' + t.dims)
  return t.data
}

/** Send bounded checkpoints so even a failed later stage leaves evidence. */
function emit(progress, patch = {}) {
  postMessage({ progress, patch })
}

/** Replay every native prefix using an independent attention cache for this path. */
async function replay(name, hidden, ref, initial, api) {
  let past = null
  const steps = []
  const start = submissions
  try {
    for (const [index, step] of ref.trace.entries()) {
      const ids = new api.Tensor(
        'int64',
        BigInt64Array.from(step.ids, BigInt),
        [1, step.ids.length],
      )
      const before = submissions
      const out = await pipe.model.forward({
        encoder_outputs: hidden,
        decoder_input_ids: ids,
        past_key_values: past,
      })
      past = api.labCache(out, past)
      const logits = out.logits
      if (logits.type !== 'float32' || logits.dims.at(-1) !== initial.length)
        throw Error('Unexpected logits')
      const values = logits.data.subarray(-initial.length)
      const row = {
        ...compare(values, step),
        step: index + 1,
        submissions: submissions - before,
      }
      row.gpuTokens = pipe.tokenizer.decode(
        row.gpuTop.slice(0, 1).map((pair) => pair[0]),
      )
      row.cpuTokens = pipe.tokenizer.decode([step.top[0][0]])
      if (index === 0) row.fullLogits = difference(values, initial)
      steps.push(row)
      const retained = new Set(Object.values(past))
      for (const t of Object.values(out))
        if (t.location === 'gpu-buffer' && !retained.has(t)) t.dispose()
      if (index % 8 === 0 || index + 1 === ref.trace.length || row.invalid)
        emit(name + ' · ' + steps.length + '/' + ref.trace.length, {
          [name]: { steps, submissions: submissions - start },
        })
      if (!row.submissions) throw Error('No GPU activity at step ' + row.step)
      if (row.invalid) throw Error('Nonfinite logits at step ' + row.step)
    }
    if (submissions === start) throw Error('No GPU activity during replay')
  } finally {
    await past?.dispose()
    emit(name + ' · ' + steps.length + ' steps', {
      [name]: {
        steps,
        submissions: submissions - start,
        firstDifferentWinner:
          steps.find((r) => r.sameWinner === false)?.step ?? null,
      },
    })
  }
}

/** Run the same encoder on fixed CPU features and on browser features. */
async function encode(name, input, cpuHidden, api) {
  const before = submissions
  const { last_hidden_state: hidden } = await api.labEncode(pipe.model, {
    input_features: input,
  })
  const stats = difference(data(hidden, [1, 1500, 1280]), cpuHidden)
  emit(name, { [name]: { ...stats, submissions: submissions - before } })
  if (before === submissions || stats.invalid)
    throw Error(name + ' failed numerical or GPU check')
  return hidden
}

/** Diagnose a single no-timestamps clip, then verify unconstrained decoding. */
async function diagnose({ pcm, id }) {
  const ref = await (await fetch('./cpu.json')).json()
  if (
    ref.revision !== revision ||
    ref.id !== id ||
    pcm.length !== ref.seconds * 16000 ||
    ref.trace.length !== 92
  )
    throw Error('Wrong recording or reference')
  const pcmHash = await hash(pcm)
  emit('Checking CPU reference', {
    pcmHash,
    pcmMatches: pcmHash === ref.sha256,
    expectedPcmHash: ref.sha256,
    reference: ref.reference,
    cpuText: ref.text,
    cpuVersion: ref.ort,
  })
  const [mel, hidden, initial] = await Promise.all([
    tensor('mel', 384000, ref.assets),
    tensor('hidden', 1920000, ref.assets),
    tensor('logits', 51866, ref.assets),
  ])
  const meta = await load({
    threads: 1,
    order: 'decoder-first',
    optimizations: 'disabled',
  })
  const api = await import('./transformers-fp16.js?v=6')
  emit('Loaded', { load: meta, assets: ref.assets })
  const cpuHidden = new api.Tensor('float32', hidden, [1, 1500, 1280])
  await replay('cpuHidden', cpuHidden, ref, initial, api)
  const { input_features: features } = await pipe.processor(pcm)
  const diff = difference(data(features, [1, 128, 3000]), mel)
  emit('Browser audio features', { mel: diff })
  const fixed = await encode(
    'fixedEncoder',
    new api.Tensor('float32', mel, [1, 128, 3000]),
    hidden,
    api,
  )
  await replay('fixedMel', fixed, ref, initial, api)
  if (diff.invalid) throw Error('Nonfinite audio features')
  const local = await encode('localEncoder', features, hidden, api)
  await replay('browserMel', local, ref, initial, api)
  emit('Free transcription')
  const before = submissions
  const { text } = await pipe(pcm, {
    language: 'nl',
    task: 'transcribe',
    return_timestamps: false,
    num_beams: 1,
    do_sample: false,
  })
  if (before === submissions)
    throw Error('No GPU activity during transcription')
  const counts = score(ref.reference, text)
  emit('Scored', {
    free: {
      text,
      ...counts,
      wer: counts.wordErrors / counts.words,
      submissions: submissions - before,
    },
  })
}

// Keep WebGPU failures and numerical mismatches distinct from a successful run.
self.onmessage = async ({ data }) => {
  try {
    await diagnose(data)
    postMessage({ done: true, status: 'completed' })
  } catch (e) {
    postMessage({
      done: true,
      status:
        stage === 'unsupported' && /adapter|shader-f16/.test(String(e))
          ? 'unsupported'
          : 'failed',
      error: String(e)
        .replace(/https?:[^\s]+/g, '[url]')
        .slice(0, 600),
    })
  }
}
