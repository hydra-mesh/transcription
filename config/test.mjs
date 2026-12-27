import {
  controls,
  rank,
  prioritize,
  recipes,
  series7Overrides,
} from '../bench/plan.js'
import assert from 'node:assert/strict'
import { resolveSettings, defaults, decodeOptions } from './index.ts'
assert.deepEqual(resolveSettings(), defaults)
assert.equal(resolveSettings().encoderOptimization, 'extended')
assert.equal(resolveSettings().decoderOptimization, 'disabled')
assert.equal(
  resolveSettings({ decoder: 'q4f16' }).encoderOptimization,
  'extended',
)
for (const [name, overrides] of controls) {
  const resolved = resolveSettings(series7Overrides(overrides))
  const expected = ['basic', 'extended', 'all'].includes(name)
    ? name
    : 'disabled'
  assert.equal(resolved.encoderOptimization, expected, name)
  assert.equal(resolved.decoderOptimization, 'disabled', name)
}
const s = resolveSettings({
  language: 'nl',
  segmentTimestamps: true,
  windowMs: 12000,
  strideMs: 1000,
})
assert.equal(decodeOptions(s).stride_length_s, 1)
assert.equal(decodeOptions(s).language, 'nl')
assert.equal(decodeOptions(s).chunk_length_s, 12)
assert.equal(decodeOptions(s).return_timestamps, true)
assert.deepEqual(resolveSettings({ ...s, ...defaults }), defaults)
assert(Object.isFrozen(s) && Object.isFrozen(defaults))
for (const bad of [
  null,
  [],
  { a: 1 },
  { decoder: 'int8' },
  { encoderOptimization: null },
  { windowMs: 30001 },
  { strideMs: 15000 },
  { maxNewTokens: 0 },
  { segmentTimestamps: 'false' },
  { language: 'auto' },
  { language: undefined },
  JSON.parse('{"__proto__":1}'),
])
  assert.throws(() => resolveSettings(bad))

for (const [, settings] of controls)
  for (const recipe of Object.values(recipes))
    resolveSettings({ ...settings, ...recipe })
assert.equal(prioritize([{ cosine: 0.9, name: '/conv1' }]).first, 'conv')
const rows = { 'plain-nl': { wer: 0 }, 'plain-en': { wer: 0.5 } }
assert.deepEqual(
  rank({ baseline: { rows }, mixed: { rows: { 'plain-nl': { wer: 0 } } } }, [
    'nl',
    'en',
  ]),
  [{ name: 'baseline', key: 'plain', wer: 0.25 }],
)
