// Experimental replay. Use a single WASM thread for the competing model.
import { pipeline, env } from './transformers.min.js'
env.allowLocalModels = false
if (!new URL(location.href).searchParams.has('hub'))
  env.remoteHost = location.origin + '/hf/'
env.backends.onnx.wasm.numThreads = 1
env.backends.onnx.wasm.wasmPaths = new URL('./', location.href).href
try {
  const generate = await pipeline(
    'text-generation',
    'HuggingFaceTB/SmolLM2-135M-Instruct',
    {
      revision: '12fd25f77366fa6b3b4b768ec3050bf629380bac',
      device: 'wasm',
      dtype: 'q8',
    },
  )
  const start = performance.now()
  for (let i = 1; performance.now() - start < 480000; i++) {
    await generate('Describe how rain forms in a cloud.', {
      max_new_tokens: 32,
      do_sample: false,
    })
    postMessage({ cycles: i })
  }
  postMessage({ error: 'LLM time budget exhausted' })
} catch (e) {
  postMessage({ error: String(e) })
}
