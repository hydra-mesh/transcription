let infer, gpuFeatures
async function load({ engine, model, device, threads, dtype }) {
  const turbo = model.endsWith('turbo')
  const revision =
    engine === 'cpp'
      ? '5359861c739e955e79d9a303bcbc70fb988958b1'
      : turbo
        ? '360ebcde2559d60bb474678be3c1de9ef347d01a'
        : '3b6257ad5e67aa523c7c07f4fea04d445eecc4a6'
  const root = 'https://huggingface.co/'
  let submissions = 0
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
    if ((dtype === 'fp16' || dtype === 'q4f16') && !gpuFeatures.shaderF16)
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
      const suffix = dtype === 'q8' ? 'quantized' : dtype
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
              suffix +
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
    progress_callback: (p) => {
      if (p.status === 'progress')
        postMessage({ progress: p.file + ' ' + Math.round(p.progress) + '%' })
    },
  })
  infer = async (pcm, language) => {
    const start = submissions
    const out = await pipe(pcm, {
      language,
      task: 'transcribe',
      return_timestamps: true,
      num_beams: 1,
      do_sample: false,
    })
    if (device === 'webgpu' && submissions === start)
      throw Error('No WebGPU queue submissions during inference')
    return out.text
  }
  return {
    revision,
    gpuFeatures,
    graphsBefore,
    graphsAfter: await cachedGraphs(),
    provider:
      device === 'wasm'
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
    postMessage({ value, ms: performance.now() - start })
  } catch (e) {
    postMessage({
      gpuFeatures,
      error: String(e),
      ms: performance.now() - start,
    })
  }
}
