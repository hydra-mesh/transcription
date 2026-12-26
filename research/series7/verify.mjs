import { gunzipSync } from 'node:zlib'
import { readFileSync, openSync, readSync, closeSync } from 'node:fs'
import { InferenceSession } from 'onnxruntime-node'
import { editFor } from '../../bench/edits.js'
const patches = JSON.parse(
  gunzipSync(readFileSync('research/series7/patches.bin')),
)
const edit = editFor(patches, process.argv[3])
const data = new Uint8Array(1274316249 + edit.delta)
const fd = openSync(process.argv[2], 'r')
if (readSync(fd, data, 0, 1274316249) !== 1274316249)
  throw Error('Truncated graph')
closeSync(fd)
await edit.apply(data)
const s = await InferenceSession.create(data, {
  graphOptimizationLevel: 'disabled',
  intraOpNumThreads: 4,
})
console.log(process.argv[3], s.outputNames.length)
await s.release()
