let infer, gpuFeatures, webnn
async function load({ engine, model, device, threads, dtype, decoding }) {
  const turbo = model.endsWith('turbo')
  const revision =
    engine === 'cpp'
      ? '5359861c739e955e79d9a303bcbc70fb988958b1'
      : turbo
        ? '360ebcde2559d60bb474678be3c1de9ef347d01a'
        : '3b6257ad5e67aa523c7c07f4fea04d445eecc4a6'
  const root = 'https://huggingface.co/'
  let submissions = 0
  let session_options
  if (device.startsWith('webnn-')) {
    const deviceType = device.slice(6)
    webnn = { requested: deviceType, contextCreated: false, dispatches: 0 }
    let context
    try {
      context = await navigator.ml.createContext({ deviceType })
    } catch {
      throw Error('WebNN unavailable')
    }
    webnn.contextCreated = true
    const dispatch = context.dispatch
    if (!dispatch) throw Error('No WebNN dispatch')
    context.dispatch = function (...args) {
      const result = dispatch.apply(this, args)
      webnn.dispatches++
      return result
    }
    session_options = {
      executionProviders: [{ name: 'webnn', context }],
      freeDimensionOverrides: { batch_size: 1 },
    }
  }
  if (device === 'webgpu') {
    const adapter = await navigator.gpu?.requestAdapter()
    if (
      !adapter ||
      adapter.info?.isFallbackAdapter ||
      adapter.isFallbackAdapter ||
      /swiftshader|llvmpipe/i.test(adapter.info?.description)
    )
      throw Error('No non-fallback WebGPU adapter')
    gpuFeatures = {
      shaderF16: adapter.features.has('shader-f16'),
      maxBufferBytes: adapter.limits.maxBufferSize,
      maxStorageBindingBytes: adapter.limits.maxStorageBufferBindingSize,
    }
    if (
      (typeof dtype === 'object' || dtype === 'fp16' || dtype === 'q4f16') &&
      !gpuFeatures.shaderF16
    )
      throw Error('Missing shader-f16')
    const submit = GPUQueue.prototype.submit
    GPUQueue.prototype.submit = function (...args) {
      submissions++
      return submit.apply(this, args)
    }
  }
  if (engine === 'cpp') {
    const { initWhisper } = await import('./cpp/index.js')
    const filePath =
      root +
      'ggerganov/whisper.cpp/resolve/' +
      revision +
      '/ggml-' +
      model +
      '-q5_0.bin'
    const ctx = await initWhisper({
      filePath,
      worker: false,
      useGpu: device === 'webgpu',
      maxModelBytes: 1100000000,
    })
    const { useGpu, cacheHit, bytes } = ctx.getModelInfo()
    if (device === 'webgpu' && !useGpu)
      throw Error('whisper.cpp fell back to CPU')
    infer = async (pcm, language) => {
      const start = submissions
      const result = (
        await ctx.transcribeData(pcm, {
          language,
          maxThreads: threads,
          temperature: 0,
          temperatureInc: 0,
          bestOf: 1,
          beamSize: 1,
        }).promise
      ).result
      if (useGpu && submissions === start)
        throw Error('No WebGPU queue submissions during inference')
      return result
    }
    return {
      revision,
      cacheHit,
      bytes,
      provider: useGpu
        ? 'WebGPU (check queue per call, mixed ops possible)'
        : 'WASM',
    }
  }
  if (engine === 'wrapper') {
    if (!turbo || device !== 'auto')
      throw Error('Wrapper supports Turbo with automatic device only')
    const { BrowserWhisper } = await import('./wrapper.js')
    const ctx = new BrowserWhisper({
      model: 'whisper-' + model,
      quantization: dtype,
    })
    await ctx.downloadModel({
      onProgress: (p) => postMessage({ progress: p.progress }),
    })
    infer = async (pcm, language) => {
      let text = ''
      for await (const part of ctx.transcribePCM(pcm, { language }))
        text += part.text + ' '
      return text
    }
    return {
      revision: 'main (wrapper default)',
      provider: 'automatic, unverified',
    }
  }
  const { pipeline, env } = await import('./transformers.min.js')
  env.allowLocalModels = false
  env.remoteHost = root
  env.backends.onnx.wasm.numThreads = threads
  env.backends.onnx.wasm.wasmPaths = new URL('./', import.meta.url).href
  const id = 'onnx-community/whisper-' + model + (turbo ? '' : '-ONNX')
  async function cachedGraphs() {
    try {
      const keys = await (await caches.open(env.cacheKey)).keys()
      const suffix = (name) =>
        typeof dtype === 'object'
          ? dtype[name]
          : dtype === 'q8'
            ? 'quantized'
            : dtype
      return ['encoder_model', 'decoder_model_merged'].filter((name) =>
        keys.some(
          (k) =>
            k.url ===
            root +
              id +
              '/resolve/' +
              revision +
              '/onnx/' +
              name +
              '_' +
              suffix(name) +
              '.onnx',
        ),
      ).length
    } catch {
      return null
    }
  }
  const graphsBefore = await cachedGraphs()
  const pipe = await pipeline('automatic-speech-recognition', id, {
    revision,
    device,
    dtype,
    session_options,
    progress_callback: (p) => {
      if (p.status === 'progress')
        postMessage({ progress: p.file + ' ' + Math.round(p.progress) + '%' })
    },
  })
  infer = async (pcm, language) => {
    const start = submissions
    const before = webnn?.dispatches
    const out = await pipe(pcm, {
      language,
      task: 'transcribe',
      return_timestamps: decoding !== 'plain',
      num_beams: 1,
      do_sample: false,
    })
    if (device === 'webgpu' && submissions === start)
      throw Error('No WebGPU queue submissions during inference')
    if (webnn && webnn.dispatches === before) throw Error('No WebNN dispatch')
    return out.text
  }
  return {
    revision,
    gpuFeatures,
    graphsBefore,
    graphsAfter: await cachedGraphs(),
    provider: webnn
      ? 'WebNN dispatch checked per call · target requested, physical device unverified'
      : device === 'wasm'
        ? 'WASM'
        : 'WebGPU (check queue per call, mixed ops possible)',
  }
}
onmessage = async ({ data }) => {
  const start = performance.now()
  try {
    const value = data.pcm
      ? await infer(data.pcm, data.language)
      : await load(data)
    postMessage({ value, webnn, ms: performance.now() - start })
  } catch (e) {
    postMessage({
      gpuFeatures,
      webnn,
      error: String(e),
      ms: performance.now() - start,
    })
  }
}
