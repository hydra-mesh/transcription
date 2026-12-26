import { graph } from './synthetic.js'
import * as ort from './ort.webgpu.min.mjs'
let submissions = 0
onmessage = async ({ data: { backend, precision, threads } }) => {
  let stage = 'init'
  try {
    ort.env.wasm.numThreads = threads
    ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href
    if (backend === 'webgpu') {
      const adapter = await navigator.gpu?.requestAdapter()
      if (
        !adapter ||
        adapter.info?.isFallbackAdapter ||
        adapter.isFallbackAdapter ||
        /swiftshader|llvmpipe/i.test(adapter.info?.description)
      )
        throw Error('software or missing adapter')
      if (precision.endsWith('f16') || precision === 'fp16')
        if (!adapter.features.has('shader-f16'))
          throw Error('shader-f16 missing')
      const submit = GPUQueue.prototype.submit
      GPUQueue.prototype.submit = function (...args) {
        submissions++
        return submit.apply(this, args)
      }
    }
    let frames = 1500
    for (stage of ['decoder', 'cross', 'head', 'encoder']) {
      postMessage({ stage })
      const start = performance.now()
      const { model, input, dims, type } = graph(precision, stage, frames)
      const built = performance.now()
      const session = await ort.InferenceSession.create(model, {
        executionProviders: [backend],
      })
      try {
        const feeds = { x: new ort.Tensor(type, input, dims) }
        const ready = performance.now()
        const run = async () => {
          const before = submissions
          const timer = performance.now()
          const out = await session.run(feeds)
          const elapsed = performance.now() - timer
          const tensor = out[session.outputNames[0]]
          const y = tensor.data
          const valid =
            type === 'float16' && y instanceof Uint16Array
              ? (v) => (v & 0x7c00) !== 0x7c00
              : Number.isFinite
          if (!y.length || !y.every(valid) || !y.some((v) => v !== 0))
            throw Error('invalid output')
          tensor.dispose()
          if (backend === 'webgpu' && submissions === before)
            throw Error('no GPU submission')
          return elapsed
        }
        const warmMs = await run()
        const samples = []
        do {
          samples.push(await run())
        } while (samples.length < 5 && performance.now() - ready - warmMs < 120)
        if (
          stage === 'decoder' &&
          (warmMs > 75 || performance.now() - start > 5000)
        )
          frames = 100
        postMessage({
          stage,
          metric: {
            rows: dims[0],
            scale: ['cross', 'encoder'].includes(stage) ? 1500 / frames : 1,
            buildMs: built - start,
            setupMs: ready - built,
            warmMs,
            samples,
            bytes: model.length,
            submissions,
          },
        })
      } finally {
        await session.release()
      }
    }
    postMessage({ done: true })
  } catch (e) {
    postMessage({ stage, error: String(e).slice(0, 320) })
  }
}
