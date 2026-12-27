// Phase 1. One dedicated worker owns one WASM pipeline. The host owns windowing.
import { env, pipeline } from './transformers.min.js'

const models = new Map([
  ['tiny', {
    repo: 'Xenova/whisper-tiny',
    revision: '5332fcc35e32a33b86612b9a57a89be7906102b1',
  }],
  ['large-v3-turbo', {
    repo: 'onnx-community/whisper-large-v3-turbo',
    revision: '360ebcde2559d60bb474678be3c1de9ef347d01a',
  }],
])
let pipe, defaultTimestamps
let busy = false

/** Fail on misspelled or unsupported controls instead of reporting a false comparison. */
function checkKeys(data, keys) {
  if (Object.keys(data).some((key) => !keys.includes(key)))
    throw Error('Unsupported option')
}

/** Load one pinned model from the integration host, including any implicit config reads. */
async function load(data) {
  if (pipe) throw Error('Model already loaded')
  checkKeys(data, ['engine', 'model', 'device', 'threads', 'dtype', 'decoding'])
  const { engine, model, device, threads, dtype, decoding } = data
  if (
    engine !== 'transformers' || device !== 'wasm' || threads !== 1 ||
    dtype !== 'q8' || !models.has(model) || !['plain', 'segments'].includes(decoding)
  ) throw Error('Unsupported model or settings')
  const { repo, revision } = models.get(model)
  env.allowLocalModels = false
  env.useBrowserCache = false
  env.remoteHost = self.location.origin + '/'
  env.remotePathTemplate = '{model}/resolve/' + revision + '/'
  env.backends.onnx.wasm.numThreads = threads
  env.backends.onnx.wasm.wasmPaths = new URL('./', import.meta.url).href
  pipe = await pipeline('automatic-speech-recognition', repo, {
    revision, device, dtype,
    progress_callback(event) {
      if (event.status === 'progress')
        self.postMessage({ progress: event.file + ' ' + Math.round(event.progress) + '%' })
    },
  })
  defaultTimestamps = decoding === 'segments'
  return { value: { ...data, provider: 'WASM', repo, revision } }
}

/** Decode one mono window. Overrides apply to this call only. */
async function infer(data) {
  if (!pipe) throw Error('Load model first')
  checkKeys(data, ['pcm', 'language', 'timestamps'])
  const { pcm, language, timestamps = defaultTimestamps } = data
  if (!['nl', 'en'].includes(language) || typeof timestamps !== 'boolean')
    throw Error('Invalid language or timestamps')
  if (!(pcm instanceof Float32Array) || !pcm.length || pcm.length > 480000)
    throw Error('Expected 1 to 480000 Float32 samples')
  for (let i = 0; i < pcm.length; i++) {
    if (!Number.isFinite(pcm[i]) || Math.abs(pcm[i]) > 1)
      throw Error('Invalid normalized PCM')
  }
  const audit = {
    language,
    task: 'transcribe',
    return_timestamps: timestamps,
    num_beams: 1,
    do_sample: false,
  }
  const result = await pipe(pcm, { ...audit })
  if (typeof result?.text !== 'string') throw Error('Missing transcript')
  return { value: result.text, audit }
}

/** Reply in lockstep. Concurrent requests cannot be correlated by this protocol. */
self.onmessage = async ({ data }) => {
  const start = performance.now()
  if (busy) return self.postMessage({ error: 'Worker busy', ms: 0 })
  busy = true
  try {
    const reply = await (Object.hasOwn(data, 'pcm') ? infer(data) : load(data))
    self.postMessage({ ...reply, ms: performance.now() - start })
  } catch (error) {
    self.postMessage({ error: String(error), ms: performance.now() - start })
  } finally {
    busy = false
  }
}
