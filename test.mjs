import assert from 'node:assert/strict'
import { score } from './bench/score.js'
assert.deepEqual(score('Één, twee!', 'één twee'), {
  words: 2,
  wordErrors: 0,
  chars: 7,
  charErrors: 0,
})
assert.equal(score('one two three', 'one three').wordErrors, 1)
assert.equal(score('one two', 'one one two').wordErrors, 1)
assert.equal(score('abc', 'axc').charErrors, 1)
assert.equal(score('abc', '').wordErrors, 1)

import { order, joinClips } from './bench/windows.js'
assert.deepEqual(order('joined'), order('split'))
const fixture = order('split').map((i) => ({
  language: i < 4 ? 'nl' : 'en',
  id: String(i),
  reference: 'x' + i,
  pcm: Float32Array.of(i),
}))
const [nl, en] = joinClips(fixture)
assert.deepEqual([...nl.pcm], [0, 1, 2])
assert.deepEqual([...en.pcm], [4, 5, 7])
assert.equal(en.reference, 'x4 x5 x7')
assert.throws(
  () =>
    joinClips([...fixture, { language: 'nl', pcm: new Float32Array(480000) }]),
  /length/,
)

import { laptopProfiles } from './bench/suite.js'
const profiles = laptopProfiles('Idle')
assert.equal(profiles.length, 5)
assert.ok(
  profiles.every(
    (p) => p.mode === 'joined' && p.engine === 'direct' && p.load === 'Idle',
  ),
)
assert.deepEqual(
  profiles.map((p) => p.threads),
  [8, 6, 4, 8, 4],
)
assert.deepEqual(
  profiles.map((p) => p.device),
  ['wasm', 'wasm', 'wasm', 'wasm', 'webgpu'],
)
