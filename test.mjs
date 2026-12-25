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

import {
  precisionProfiles,
  replayCandidate,
  replayProfile,
} from './bench/suite.js'
const trials = precisionProfiles(4)
assert.deepEqual(
  trials.map((t) => t.dtype),
  ['q4', 'q4', 'q4', 'fp16', 'q4f16', 'q4', 'q8'],
)
const measured = (p, ms, errors) => ({
  ...p,
  status: 'completed',
  rtf: ms / 1000,
  clips: [
    { seconds: 1, ms, words: 10, wordErrors: errors },
    { seconds: 1, ms: 200, words: 10, wordErrors: 0 },
  ],
})
const rows = [
  measured(trials[0], 1100, 0),
  measured(trials[1], 400, 3),
  measured(trials[2], 500, 2),
  measured(trials[6], 300, 2),
]
assert.equal(replayCandidate(rows, 'webgpu'), undefined)
assert.equal(replayCandidate(rows, 'wasm'), rows[3])
assert.equal(replayProfile(rows[3]).mode, 'joined-paced')
assert.equal(
  replayCandidate([{ ...rows[2], status: 'failed' }], 'wasm'),
  undefined,
)

const { windowProfiles } = await import('./bench/suite.js')
const windows = windowProfiles(4)
assert.equal(windows.length, 16)
assert.deepEqual(
  windows.slice(6, 12),
  windows.slice(0, 6).map((o) => ({ ...o, mode: 'split-paced' })),
)
assert.deepEqual(windows[2].dtype, {
  encoder_model: 'fp16',
  decoder_model_merged: 'q4f16',
})
assert.deepEqual(windows[3].dtype, {
  encoder_model: 'q4f16',
  decoder_model_merged: 'fp16',
})
assert.deepEqual(
  windows.slice(12, 15).map((o) => o.device),
  ['webnn-npu', 'webnn-gpu', 'webnn-cpu'],
)
assert.equal(windows.at(-1).mode, 'preflight')
