// Phase 1 only. One disposable module worker owns one order/optimization pair.
const revision = '3b6257ad5e67aa523c7c07f4fea04d445eecc4a6'
const id = 'onnx-community/whisper-large-v3-ONNX'
const root = 'https://huggingface.co/'
const base = root + id + '/resolve/' + revision + '/onnx/'
const sizes = new Map([
  [base + 'encoder_model_fp16.onnx', 1274316249],
  [base + 'decoder_model_merged_fp16.onnx', 1815335624],
])
let stage = 'unsupported',
  gpuFeatures,
  pipe,
  submissions = 0
const graphs = []

// Provide an exportable checkpoint even if a later allocation crashes the worker.
function report(next, progress) {
  stage = next
  postMessage({ progress, stage, graphs, gpuFeatures })
}

// Fail before downloading weights if this worker cannot verify GPU execution.
async function preflight() {
  const adapter = await navigator.gpu?.requestAdapter({
    powerPreference: 'high-performance',
  })
  if (
    !adapter ||
    adapter.isFallbackAdapter ||
    adapter.info?.isFallbackAdapter ||
    /swiftshader|llvmpipe|lavapipe|software/i.test(adapter.info?.description)
  )
    throw Error('No non-fallback WebGPU adapter')
  gpuFeatures = {
    shaderF16: adapter.features.has('shader-f16'),
    maxBufferBytes: adapter.limits.maxBufferSize,
    maxStorageBindingBytes: adapter.limits.maxStorageBufferBindingSize,
  }
  if (!gpuFeatures.shaderF16) throw Error('Missing shader-f16')
  const submit = GPUQueue.prototype.submit
  // Count successful queue submissions separately for each inference.
  GPUQueue.prototype.submit = function (...args) {
    const result = submit.apply(this, args)
    submissions++
    return result
  }
}

// Reuse series 3 cache entries. Never clone or cache newly fetched GB-sized bodies.
async function readFile(url, init, graph, fetchFile, cache) {
  const started = performance.now()
  const name = graph.name
  report('fetch', 'Opening ' + name)
  const cached = await cache?.match(url).catch(() => undefined)
  graph.source = cached ? 'cache' : 'fetch'
  const response = cached || (await fetchFile(url, init))
  if (response.status !== 200 || !response.body)
    throw Error(name + ' HTTP ' + response.status)
  report('allocate', 'Allocating ' + name)
  const data = new Uint8Array(graph.expected)
  const reader = response.body.getReader()
  report('stream', 'Reading ' + name)
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    const before = graph.bytes
    if (before + value.length > graph.expected)
      throw Error(name + ' exceeds pinned byte count')
    data.set(value, before)
    graph.bytes += value.length
    if (before >>> 25 !== graph.bytes >>> 25)
      report(
        'stream',
        name + ' ' + Math.floor((100 * graph.bytes) / graph.expected) + '%',
      )
  }
  if (graph.bytes !== graph.expected) throw Error(name + ' incomplete')
  graph.readMs = performance.now() - started
  return data.buffer
}

// Transformers.js 4.3.1 serializes ORT creation but fetches both graphs in parallel.
// Defer even opening the second response until the first session exists.
async function serialize(env, LabSession, order) {
  const cache = await self.caches?.open(env.cacheKey).catch(() => undefined)
  env.useBrowserCache = false
  const fetchFile = env.fetch
  let unlock
  // Resolve only after the first graph has compiled successfully.
  const gate = new Promise((resolve) => {
    unlock = resolve
  })
  const first = order === 'decoder-first' ? 'decoder' : 'encoder'
  // The pinned loader calls arrayBuffer once when no progress callback is passed.
  env.fetch = async (input, init) => {
    const url = String(input)
    if (!sizes.has(url)) {
      if (url.endsWith('.onnx')) throw Error('Unexpected ONNX file')
      const cached = await cache?.match(url).catch(() => undefined)
      return cached || fetchFile(input, init)
    }
    const name = url.slice(base.length)
    if (!name.startsWith(first)) await gate
    const graph = { name, expected: sizes.get(url), bytes: 0 }
    graphs.push(graph)
    return {
      status: 200,
      // Supply the one pinned-size allocation without Response(buffer) copying it.
      arrayBuffer: () => readFile(url, init, graph, fetchFile, cache),
    }
  }
  const create = LabSession.create.bind(LabSession)
  // Instrument only the two Whisper graphs. ORT may also build small helper graphs.
  LabSession.create = async (buffer, options) => {
    const graph = graphs.at(-1)
    if (!graph || buffer.byteLength !== graph.expected)
      return create(buffer, options)
    report('compile', 'Creating session for ' + graph.name)
    const start = performance.now()
    const session = await create(buffer, options)
    graph.compileMs = performance.now() - start
    report('compiled', 'Ready: ' + graph.name)
    unlock()
    return session
  }
}

// Load the pinned multilingual full checkpoint. Never substitute Turbo or Q4.
async function load({
  threads = 1,
  optimizations = 'disabled',
  order = 'decoder-first',
}) {
  await preflight()
  report('runtime', 'Preparing Transformers.js')
  if (
    !['decoder-first', 'encoder-first'].includes(order) ||
    !['disabled', 'basic', 'extended', 'all'].includes(optimizations)
  )
    throw Error('Invalid load configuration')
  const { pipeline, env, LabSession } = await import(
    './transformers-fp16.js?v=6'
  )
  env.allowLocalModels = false
  env.remoteHost = root
  // Pin discovery too. The pipeline metadata probe otherwise resolves config on main.
  env.remotePathTemplate = '{model}/resolve/' + revision + '/'
  env.backends.onnx.wasm.numThreads = threads
  env.backends.onnx.wasm.wasmPaths = new URL('./', import.meta.url).href
  await serialize(env, LabSession, order)
  pipe = await pipeline('automatic-speech-recognition', id, {
    revision,
    device: 'webgpu',
    dtype: 'fp16',
    session_options: { graphOptimizationLevel: optimizations },
  })
  if (graphs.length !== 2 || graphs.some((g) => g.compileMs == null))
    throw Error('Missing graph compilation evidence')
  stage = 'ready'
  return {
    revision,
    order,
    optimizations,
    threads,
    gpuFeatures,
    graphs,
    provider: 'WebGPU submissions checked per clip; mixed operators possible',
  }
}

// Keep series 4 defaults and expose segment timing for series 5.
async function infer({ pcm, language, timestamps = true, details = false }) {
  stage = 'inference'
  const before = submissions
  const out = await pipe(pcm, {
    language,
    task: 'transcribe',
    return_timestamps: timestamps,
    num_beams: 1,
    do_sample: false,
  })
  if (submissions === before)
    throw Error('No WebGPU queue submissions during inference')
  if (details)
    return {
      value: out.text,
      timestamps,
      segments: timestamps
        ? (out.chunks ?? []).map(({ text, timestamp }) => ({ text, timestamp }))
        : null,
    }
  return out.text
}

// Accept a single load, then one PCM request at a time until controller teardown.
self.onmessage = async ({ data }) => {
  const start = performance.now()
  const before = submissions
  let result
  try {
    const value = data.pcm ? await infer(data) : await load(data)
    result = data.pcm && data.details ? value : { value }
  } catch (e) {
    result = {
      error: String(e)
        .replace(/https?:[^\s]+/g, '[url]')
        .slice(0, 600),
    }
  }
  postMessage({
    ...result,
    stage,
    ms: performance.now() - start,
    submissions: submissions - before,
    graphs,
    gpuFeatures,
  })
}

// Expose the same pipeline and queue counter to the numerical comparison worker.
export { load, pipe, submissions, revision, stage }
