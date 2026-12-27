/** Keep the original unfused control for every series 7 experiment unless explicitly varied. */
export function series7Overrides(overrides = {}) {
  return {
    encoderOptimization: 'disabled',
    decoderOptimization: 'disabled',
    ...overrides,
  }
}

/** Each row changes one graph setting relative to the named control. */
export const controls = [
  ['baseline', {}],
  ['mixed', { decoder: 'q4f16' }],
  ['reverse', { encoder: 'q4f16' }],
  ['compact', { encoder: 'q4f16', decoder: 'q4f16' }],
  ...['basic', 'extended', 'all'].map((encoderOptimization) => [
    encoderOptimization,
    { encoderOptimization },
  ]),
  ...['conv', 'mean', 'softmax', 'attention', 'combined'].map((p) => [
    p,
    {},
    p,
  ]),
]

/** Keep the number of recognition comparisons independent of adapter speed. */
export const recipes = {
  plain: {},
  timestamps: { segmentTimestamps: true },
  timedShort: { windowMs: 15000, segmentTimestamps: true },
  short: { windowMs: 15000 },
  overlap: { windowMs: 15000, strideMs: 2000 },
  timedOverlap: { windowMs: 15000, strideMs: 2000, segmentTimestamps: true },
}

/** Only complete NL/EN pairs compete. Keep the CPU intervention out of scoring. */
export function rank(groups, ids, keys = ['plain'], candidates = controls) {
  const scores = []
  for (const [name] of candidates) {
    for (const key of keys) {
      const rows = ids.map((id) => groups[name]?.rows[key + '-' + id])
      if (!rows.every((row) => row && !row.error && Number.isFinite(row.wer)))
        continue
      scores.push({ name, key, wer: (rows[0].wer + rows[1].wer) / 2 })
    }
  }
  return scores.sort((a, b) => a.wer - b.wer)
}

/** Use the largest sampled cosine drop to order probes, never to declare causality. */
export function prioritize(layers = []) {
  let worst = 0,
    previous = 1,
    first = 'mean',
    location = null
  for (const layer of layers) {
    if (layer.cosine === null) continue
    const drop = previous - layer.cosine
    if (drop > worst) {
      worst = drop
      location = layer.name
      first = !location.includes('layers.')
        ? 'conv'
        : location.includes('/Add_output')
          ? 'attention'
          : 'mean'
    }
    previous = layer.cosine
  }
  return { first, location, drop: worst }
}
