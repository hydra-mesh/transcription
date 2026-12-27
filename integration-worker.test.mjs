import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import test from 'node:test'

// Load the unmodified browser module. Only the external ASR engine is mocked.
const hooks = registerHooks({
  resolve(name, context, next) {
    if (name !== './transformers.min.js') return next(name, context)
    return {
      shortCircuit: true,
      url: 'data:text/javascript,export const {env,pipeline}=globalThis.self',
    }
  },
})
const replies = []
const calls = []
const loads = []
globalThis.self = {
  location: { origin: 'https://test.invalid' },
  env: { backends: { onnx: { wasm: {} } } },
  postMessage: (message) => replies.push(structuredClone(message)),
  async pipeline(task, repo, options) {
    loads.push({ task, repo, options })
    options.progress_callback({ status: 'progress', file: 'graph', progress: 10.4 })
    return async (pcm, options) => {
      calls.push({ pcm, options })
      return { text: 'test' }
    }
  },
}
const settings = {
  engine: 'transformers', model: 'tiny', device: 'wasm',
  threads: 1, dtype: 'q8', decoding: 'plain',
}
const pcm = new Float32Array([-1, 0, 1])

/** Exercise the worker message boundary and verify one terminal reply. */
async function send(data) {
  replies.length = 0
  await self.onmessage({ data })
  const results = replies.filter((item) => item.progress === undefined)
  assert.equal(results.length, 1)
  assert.ok(results[0].ms >= 0)
  return results[0]
}

for (const [model, repo, revision, decoding] of [
  ['tiny', 'Xenova/whisper-tiny', '5332fcc35e32a33b86612b9a57a89be7906102b1', 'plain'],
  ['large-v3-turbo', 'onnx-community/whisper-large-v3-turbo', '360ebcde2559d60bb474678be3c1de9ef347d01a', 'segments'],
]) {
  test(model + ' reuses one pinned model and audits each inference', async () => {
    await import('./bench/integration-worker.js?' + model)
    const load = { ...settings, model, decoding }
    const before = loads.length
    const { value } = await send(load)
    assert.deepEqual(value, { ...load, provider: 'WASM', repo, revision })
    assert.deepEqual(replies[0], { progress: 'graph 10%' })
    const actual = loads.at(-1)
    assert.equal(actual.task, 'automatic-speech-recognition')
    assert.equal(actual.repo, repo)
    assert.equal(actual.options.revision, revision)
    assert.equal(actual.options.device, 'wasm')
    assert.equal(actual.options.dtype, 'q8')
    assert.equal(self.env.remoteHost, self.location.origin + '/')
    assert.equal(self.env.remotePathTemplate, '{model}/resolve/' + revision + '/')
    assert.equal(self.env.backends.onnx.wasm.numThreads, 1)
    assert.equal(self.env.backends.onnx.wasm.wasmPaths, new URL('./bench/', import.meta.url).href)
    for (const [language, timestamps] of [['nl'], ['en', true], ['nl', false], ['en']]) {
      const result = await send({ pcm, language, timestamps })
      assert.equal(result.value, 'test')
      assert.deepEqual(result.audit, {
        language, task: 'transcribe', return_timestamps: timestamps ?? (decoding === 'segments'),
        num_beams: 1, do_sample: false,
      })
      assert.deepEqual(calls.at(-1), { pcm, options: result.audit })
    }
    assert.match((await send(load)).error, /already loaded/)
    assert.equal(loads.length, before + 1)
  })
}

test('rejects invalid requests before running the model', async () => {
  await import('./bench/integration-worker.js?invalid')
  const before = calls.length
  assert.match((await send({ pcm, language: 'nl' })).error, /Load model/)
  for (const override of [
    { model: 'large-v3' }, { threads: 2 }, { dtype: 'fp16' },
    { device: 'webgpu' }, { decoding: 'auto' }, { beam: 2 },
  ]) assert.match((await send({ ...settings, ...override })).error, /Unsupported/)
  await send(settings)
  for (const override of [
    { language: 'auto' }, { timestamps: 'false' }, { unknown: true },
    { pcm: [0] }, { pcm: new Float32Array() }, { pcm: new Float32Array(480001) },
    { pcm: new Float32Array([NaN]) }, { pcm: new Float32Array([1.1]) },
  ]) assert.ok((await send({ pcm, language: 'nl', ...override })).error)
  assert.equal(calls.length, before)
})

test('does not start two concurrent calls', async () => {
  await import('./bench/integration-worker.js?busy')
  await send(settings)
  replies.length = 0
  const data = { pcm, language: 'nl' }
  const before = calls.length
  await Promise.all([self.onmessage({ data }), self.onmessage({ data })])
  assert.equal(calls.length, before + 1)
  assert.equal(replies.length, 2)
  assert.equal(replies[0].error, 'Worker busy')
})
test.after(() => {
  hooks.deregister()
  delete globalThis.self
})
