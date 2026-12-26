import { gunzipSync } from 'node:zlib'
import { readFileSync as read, writeFileSync as save } from 'node:fs'
import { InferenceSession, Tensor } from 'onnxruntime-node'
const { names } = JSON.parse(gunzipSync(read('research/series7/patches.bin')))
const session = await InferenceSession.create(process.argv[2], {
  graphOptimizationLevel: 'disabled',
  intraOpNumThreads: 4,
  interOpNumThreads: 1,
  enableCpuMemArena: false,
  enableMemPattern: false,
})
const mel = new Float32Array(
  Uint8Array.from(read('research/series6/mel.bin')).buffer,
)
const out = await session.run({
  input_features: new Tensor('float32', mel, [1, 128, 3000]),
})
const cpu = new Float32Array(
  Uint8Array.from(read('research/series6/hidden.bin')).buffer,
)
const diff = out.last_hidden_state.data.reduce(
  (d, x, i) => Math.max(d, Math.abs(x - cpu[i])),
  0,
)
console.log('Final max difference vs series 6', diff)
if (diff !== 0) throw Error('Instrumentation affected reference')
const samples = new Uint16Array(names.length * 4096)
for (const [i, name] of names.entries()) {
  const t = out[name]
  if (t.type !== 'float16') throw Error(t.type)
  const bits = new Uint16Array(t.data.buffer, t.data.byteOffset, t.data.length)
  for (let j = 0; j < 4096; j++)
    samples[i * 4096 + j] = bits[(j * 104729 + 31) % bits.length]
}
save('research/series7/samples.bin', samples)
await session.release()
