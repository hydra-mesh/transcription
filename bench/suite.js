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
