export function laptopProfiles(load) {
  const turbo = 'large-v3-turbo'
  const full = 'large-v3'
  return [
    [turbo, 'wasm', 8, 'q8'],
    [turbo, 'wasm', 6, 'q8'],
    [full, 'wasm', 4, 'q8'],
    [full, 'wasm', 8, 'q8'],
    [turbo, 'webgpu', 4, 'q4'],
  ].map(([model, device, threads, dtype]) => ({
    engine: 'direct',
    model,
    device,
    threads,
    dtype,
    mode: 'joined',
    load,
  }))
}

export function precisionProfiles(threads) {
  const full = 'large-v3'
  const turbo = 'large-v3-turbo'
  return [
    [full, 'webgpu', 'q4'],
    [full, 'wasm', 'q4'],
    [turbo, 'wasm', 'q4'],
    [turbo, 'webgpu', 'fp16'],
    [turbo, 'webgpu', 'q4f16'],
    [turbo, 'webgpu', 'q4'],
    [turbo, 'wasm', 'q8'],
  ].map(([model, device, dtype]) => ({
    engine: 'direct',
    model,
    device,
    threads,
    dtype,
    mode: 'joined',
    load: 'Idle',
    series: 2,
  }))
}

// Choose independently for CPU and GPU. A quick screen never qualifies a device.
export function replayCandidate(rows, device) {
  const eligible = rows.filter(
    (r) =>
      r.status === 'completed' &&
      r.device === device &&
      r.mode === 'joined' &&
      r.clips.length === 2 &&
      r.clips.every(
        (c) => c.ms < 1000 * c.seconds && c.words > 0 && c.wordErrors < c.words,
      ),
  )
  const errors = (r) => r.clips.reduce((n, c) => n + c.wordErrors, 0)
  return eligible.sort((a, b) => errors(a) - errors(b) || a.rtf - b.rtf)[0]
}
export function replayProfile(row) {
  const { engine, model, device, threads, dtype } = row
  return {
    engine,
    model,
    device,
    threads,
    dtype,
    series: 2,
    mode: 'joined-paced',
    load: 'SmolLM2-135M Q8 CPU 1T',
  }
}

// Compare identical audio at both granularities. Precision order is encoder, decoder.
export function windowProfiles(threads) {
  const full = 'large-v3',
    turbo = 'large-v3-turbo'
  const profile = (model, dtype, device = 'webgpu', mode = 'joined') => ({
    series: 3,
    engine: 'direct',
    model,
    device,
    threads,
    dtype,
    mode,
    load: 'Idle',
  })
  const mix = (encoder_model, decoder_model_merged) => ({
    encoder_model,
    decoder_model_merged,
  })
  const base = [
    profile(full, 'q4f16'),
    profile(full, 'fp16'),
    profile(full, mix('fp16', 'q4f16')),
    profile(full, mix('q4f16', 'fp16')),
    profile(turbo, 'fp16'),
    profile(turbo, 'q4f16'),
  ]
  return [
    ...base,
    ...base.map((o) => ({ ...o, mode: 'split-paced' })),
    ...['npu', 'gpu', 'cpu'].map((type) =>
      profile(turbo, 'fp16', 'webnn-' + type),
    ),
    profile(full, 'fp32', 'webgpu', 'preflight'),
  ]
}
