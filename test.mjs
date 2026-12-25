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
