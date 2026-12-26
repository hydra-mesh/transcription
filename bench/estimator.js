// Cost illustration only. A successful component run is not a loaded checkpoint.
export function median(samples) {
  const sorted = [...samples].sort((a, b) => a - b)
  const i = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[i] : (sorted[i - 1] + sorted[i]) / 2
}
export function plans(caps, threads) {
  const work = []
  const gpu = caps?.webgpu?.value
  const add = (backend, precision, n) =>
    work.push({ backend, precision, threads: n })
  if (gpu && gpu.acceleration !== 'software' && !gpu.fallback) {
    if (gpu.shaderF16) {
      add('webgpu', 'fp16', threads)
      add('webgpu', 'q4f16', threads)
    }
    add('webgpu', 'q4', threads)
    add('webgpu', 'q8', threads)
    add('webgpu', 'fp32', threads)
  }
  if (caps?.wasm?.simd) {
    add('wasm', 'q8', threads)
    if (threads > 1) add('wasm', 'q8', 1)
    add('wasm', 'q4', threads)
  }
  return work
}
export function scenarios(rows, windowSeconds = 20, tokens = 60) {
  if (
    !(
      windowSeconds > 0 &&
      windowSeconds <= 30 &&
      Number.isInteger(tokens) &&
      tokens > 0 &&
      tokens <= 448
    )
  )
    throw Error('invalid scenario')
  const result = []
  for (const a of rows)
    for (const b of rows) {
      if (
        a.status !== 'complete' ||
        b.status !== 'complete' ||
        a.backend !== b.backend ||
        a.threads !== b.threads
      )
        continue
      if (
        a !== b &&
        ![a.precision, b.precision].every((p) => ['fp16', 'q4f16'].includes(p))
      )
        continue
      const per = (r, k) =>
        median(r.stages[k].samples) * (r.stages[k].scale ?? 1)
      const encoderMs = 32 * per(a, 'encoder')
      for (const layers of [32, 4]) {
        const decoderMs =
          layers * per(b, 'cross') +
          tokens *
            (layers * per(b, 'decoder') + (per(b, 'head') * 51866) / 4096)
        result.push({
          model: layers === 32 ? 'large-v3' : 'large-v3-turbo',
          backend: a.backend,
          threads: a.threads,
          encoder: a.precision,
          decoder: b.precision,
          windowSeconds,
          tokens,
          encoderMs,
          decoderMs,
          componentRtf: (encoderMs + decoderMs) / (1000 * windowSeconds),
          evidence: 'uncalibrated',
          loadVerified: false,
        })
      }
    }
  return result
}
