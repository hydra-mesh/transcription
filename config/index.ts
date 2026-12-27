/** Versioned phase-one recipe for the pinned full Large V3 export. */
export const version = 'large-v3-lab/2'
export const revision = '3b6257ad5e67aa523c7c07f4fea04d445eecc4a6'
const levels = ['disabled', 'basic', 'extended', 'all'] as const
const formats = ['fp16', 'q4f16'] as const
const choices = {
  encoder: formats,
  decoder: formats,
  encoderOptimization: levels,
  decoderOptimization: levels,
  language: ['nl', 'en'],
  segmentTimestamps: [true, false],
  order: ['decoder-first', 'encoder-first'],
} as const
export type Settings = Readonly<
  {
    [K in keyof typeof choices]: (typeof choices)[K][number]
  } & { windowMs: number; strideMs: number; maxNewTokens: number }
>
export type Overrides = Partial<Settings>
export const defaults: Settings = Object.freeze({
  encoder: 'fp16',
  decoder: 'fp16',
  // Opset 14 needs level 2 for WebGPU LayerNorm fusion (onnxruntime#32294).
  encoderOptimization: 'extended',
  decoderOptimization: 'disabled',
  order: 'decoder-first',
  language: 'nl',
  segmentTimestamps: false,
  windowMs: 30000,
  strideMs: 0,
  maxNewTokens: 440,
})

/** Resolve one JSON section without coercion, inherited values or mutable defaults. */
export function resolveSettings(overrides: Overrides = {}): Settings {
  if (
    !overrides ||
    typeof overrides !== 'object' ||
    ![null, Object.prototype].includes(Object.getPrototypeOf(overrides))
  )
    throw TypeError('Expected a transcription settings object')
  for (const [key, value] of Object.entries(overrides)) {
    if (!Object.hasOwn(defaults, key)) throw TypeError('Unknown setting ' + key)
    if (Object.hasOwn(choices, key)) {
      const allowed: readonly unknown[] = choices[key as keyof typeof choices]
      if (!allowed.includes(value)) throw TypeError('Invalid ' + key)
    } else if (!Number.isSafeInteger(value))
      throw TypeError('Expected integer ' + key)
  }
  const settings = { ...defaults, ...overrides }
  const { windowMs, strideMs, maxNewTokens } = settings
  if (
    windowMs < 1000 ||
    windowMs > 30000 ||
    strideMs < 0 ||
    2 * strideMs >= windowMs
  )
    throw RangeError(
      'Window must be 1–30 s with less than half overlap per side',
    )
  if (maxNewTokens < 1 || maxNewTokens > 440)
    throw RangeError('Invalid token budget')
  return Object.freeze(settings)
}

/** Translate the resolved decoding and chunking settings to Transformers.js 4.3.1. */
export function decodeOptions(s: Settings) {
  return {
    language: s.language,
    task: 'transcribe' as const,
    return_timestamps: s.segmentTimestamps,
    do_sample: false,
    num_beams: 1,
    max_new_tokens: s.maxNewTokens,
    chunk_length_s: s.windowMs / 1000,
    stride_length_s: s.strideMs / 1000,
  }
}
