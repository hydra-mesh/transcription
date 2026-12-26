import {
  load,
  pipe,
  submissions,
  preflight,
  readFile,
  base,
  sizes,
} from './fp16-worker.js?v=7'
import { difference, compare } from './trace.js?v=7'
import { editFor, digest } from './edits.js'
import { decodeOptions, resolveSettings, revision } from './config/index.js'
import { score } from '../score.js'

let cpu, hidden, mel, measurement, mode, settings

/** Reject incomplete references before measuring. */
async function asset(name, hash) {
  const bytes = await (await fetch('./' + name + '.bin')).arrayBuffer()
  if ((await digest(bytes)) !== hash) throw Error('Bad reference ' + name)
  return bytes
}

/** Decode the raw IEEE half words without relying on Float16Array support. */
function half(x) {
  const sign = x & 32768 ? -1 : 1,
    e = (x >> 10) & 31,
    m = x & 1023
  return e === 31
    ? NaN
    : sign * (e ? (1 + m / 1024) * 2 ** (e - 15) : m * 2 ** -24)
}

/** Run only the encoder to leave GPU memory available for diagnostic outputs. */
async function trace(key, manifest, edit) {
  await preflight()
  const ort = await import('./ort.webgpu.min.mjs')
  ort.env.wasm.numThreads = 1
  ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href
  const name = 'encoder_model_fp16.onnx',
    url = base + name
  const graph = { name, bytes: 0, expected: sizes.get(url) }
  const bytes = await readFile(
    url,
    {},
    graph,
    fetch,
    await caches.open('transformers-cache'),
    edit,
  )
  postMessage({ progress: 'Compiling encoder probes' })
  const s = await ort.InferenceSession.create(new Uint8Array(bytes), {
    executionProviders: ['webgpu'],
    graphOptimizationLevel: 'disabled',
  })
  const samples = new Uint16Array(
    await asset(
      'samples',
      '54382485080f222f042843fae6bed7b5f2a39d26a47fba8a2560b89fb27b3b91',
    ),
  )
  const before = submissions
  const output = await s.run({
    input_features: new ort.Tensor('float32', mel, [1, 128, 3000]),
  })
  if (submissions === before) throw Error('No GPU activity')
  const layers = []
  for (const [i, n] of manifest.names.entries()) {
    const t = output[n]
    if (!t && key === 'sparse' && (i < 4 || (i - 4) % 8)) continue
    if (t?.type !== 'float16' || t.data.length !== (i < 2 ? 3840000 : 1920000))
      throw Error('Bad tap ' + n)
    const words = new Uint16Array(
      t.data.buffer,
      t.data.byteOffset,
      t.data.length,
    )
    const actual = Float32Array.from({ length: 4096 }, (_, j) =>
      half(words[(j * 104729 + 31) % words.length]),
    )
    const expected = Float32Array.from(
      samples.subarray(i * 4096, (i + 1) * 4096),
      half,
    )
    layers.push({ name: n, ...difference(actual, expected) })
  }
  const final = difference(output.last_hidden_state.data, hidden)
  return {
    layers,
    final,
    hash: await digest(output.last_hidden_state.data),
    graph,
    submissions: submissions - before,
  }
}

/** Intervene only at a named boundary, and record the first unconstrained logits. */
function observe(session, encoder) {
  const run = session.run.bind(session)
  session.run = async (feeds, ...args) => {
    if (encoder && mode === 'fixedMel') feeds.input_features.data.set(mel)
    const before = submissions
    const out = await run(feeds, ...args)
    if (encoder) {
      measurement.encoderSubmits += submissions - before
      measurement.windows++
      if (mode) {
        const values = out.last_hidden_state.data
        if (!(values instanceof Float32Array))
          throw Error('Expected fp32 boundary')
        measurement.original = difference(values, hidden)
        if (mode === 'cpuHidden') values.set(hidden)
        measurement.used = difference(values, hidden)
        measurement.hash = await digest(values)
      }
    } else {
      measurement.decoderSubmits += submissions - before
      if (!measurement.first) {
        const values = out.logits.data.slice(-51866)
        measurement.first = mode ? compare(values, cpu.trace[0]) : true
      }
    }
    return out
  }
}

/** Compile a fresh graph pair once for an entire group of comparisons. */
async function prepare({ recipe, patch }) {
  cpu = await (await fetch('./cpu.json')).json()
  if (cpu.revision !== revision) throw Error('Wrong model revision')
  hidden = new Float32Array(await asset('hidden', cpu.assets.hidden))
  mel = new Float32Array(await asset('mel', cpu.assets.mel))
  settings = resolveSettings(recipe)
  const manifest =
    patch &&
    (await new Response(
      (await fetch('./patches.bin')).body.pipeThrough(
        new DecompressionStream('gzip'),
      ),
    ).json())
  const edit = patch && editFor(manifest, patch)
  if (['trace', 'sparse'].includes(patch)) return trace(patch, manifest, edit)
  if (edit && settings.encoder !== 'fp16') throw Error('Patch requires fp16')
  return load({ order: settings.order, lab: { settings, edit, observe } })
}

/** Score and time public PCM. Boundary substitutions are diagnostics only. */
async function decode({ clip, overrides, probe }) {
  const s = resolveSettings({ ...settings, ...overrides })
  mode = probe
  if (mode && (clip.id !== cpu.id || clip.pcm.length > 16 * s.windowMs))
    throw Error('Bad probe window')
  measurement = { windows: 0, encoderSubmits: 0, decoderSubmits: 0 }
  const start = performance.now()
  const result = await pipe(clip.pcm, decodeOptions(s))
  const ms = performance.now() - start
  if (!measurement.encoderSubmits || !measurement.decoderSubmits)
    throw Error('Missing GPU submissions')
  const seconds = clip.pcm.length / 16000
  const counts = score(clip.reference, result.text)
  return {
    settings: s,
    id: clip.id,
    language: clip.language,
    reference: clip.reference,
    text: result.text,
    segments: result.chunks,
    ...counts,
    wer: counts.wordErrors / counts.words,
    seconds,
    ms,
    rtf: ms / (seconds * 1000),
    ...measurement,
  }
}

// The page serializes commands and destroys the worker after a graph group.
self.onmessage = async ({ data }) => {
  try {
    postMessage({
      done: true,
      value: await (data.clip ? decode(data) : prepare(data)),
    })
  } catch (e) {
    postMessage({
      done: true,
      error: String(e)
        .replace(/https?:\S+/g, '[url]')
        .slice(0, 600),
    })
  }
}
