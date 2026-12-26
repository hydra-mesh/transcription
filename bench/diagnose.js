// Isolate loading and ORT compilation. Never run on page open.
import * as ort from './ort.webgpu.min.mjs'
const revision = '3b6257ad5e67aa523c7c07f4fea04d445eecc4a6'
const url =
  'https://huggingface.co/onnx-community/whisper-large-v3-ONNX/resolve/' +
  revision +
  '/onnx/decoder_model_merged_fp16.onnx'
const expected = 1815335624
onmessage = async ({ data: { backend, method, optimizations } }) => {
  const t = performance.now()
  let stage = 'runtime',
    received = 0,
    source
  function emit(fields = {}) {
    postMessage({
      revision,
      stage,
      source,
      backend,
      method,
      optimizations,
      received,
      expected,
      ms: performance.now() - t,
      ...fields,
    })
  }
  try {
    ort.env.wasm.numThreads = 1
    ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href
    if (backend === 'webgpu') {
      const a = await navigator.gpu?.requestAdapter()
      if (
        !a ||
        a.isFallbackAdapter ||
        a.info?.isFallbackAdapter ||
        /swiftshader|llvmpipe/i.test(a.info?.description) ||
        !a.features.has('shader-f16')
      )
        throw Error('physical shader-f16 adapter unavailable')
    }
    stage = 'fetch'
    emit()
    const cached = await caches.match(url).catch(() => null)
    source = cached ? 'cache' : 'fetch'
    const response = cached || (await fetch(url))
    if (!response.ok) throw Error('HTTP ' + response.status)
    stage = 'allocate'
    emit()
    let buffer
    if (method === 'stream') {
      buffer = new Uint8Array(expected)
      const reader = response.body.getReader()
      stage = 'stream'
      emit()
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        const before = received
        buffer.set(value, received)
        received += value.length
        if (received >>> 25 !== before >>> 25) emit()
      }
    } else {
      buffer = new Uint8Array(await response.arrayBuffer())
      received = buffer.length
    }
    stage = 'size'
    emit()
    if (received !== expected) throw Error('wrong byte count')
    stage = 'compile'
    emit()
    const session = await ort.InferenceSession.create(buffer, {
      executionProviders: [backend],
      graphOptimizationLevel: optimizations,
    })
    buffer = null
    const inputs = session.inputNames.length,
      outputs = session.outputNames.length
    stage = 'release'
    emit()
    await session.release()
    stage = 'released'
    emit({ inputs, outputs, done: true })
  } catch (e) {
    const message = String(e)
      .replace(/https?:[^\s]+/g, '[url]')
      .slice(0, 600)
    emit({ error: message, done: true })
  }
}
