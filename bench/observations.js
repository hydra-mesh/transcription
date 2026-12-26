// Local benchmark events, emitted without audio, text, or peer identifiers.
export function observation(opts, clips, phase, receivedSeconds = null) {
  const duration = (rows) => rows.reduce((n, c) => n + c.seconds, 0)
  const rtf = (rows) =>
    rows.length
      ? rows.reduce((n, c) => n + c.ms, 0) / (1000 * duration(rows))
      : null
  const processedSeconds = duration(clips)
  return {
    schema: 1,
    profile: {
      model: opts.model,
      device: opts.device,
      dtype: opts.dtype,
      threads: opts.threads,
      mode: opts.mode,
      load: opts.load,
    },
    phase,
    processedSeconds,
    receivedSeconds,
    unprocessedSeconds:
      receivedSeconds === null
        ? null
        : Math.max(0, receivedSeconds - processedSeconds),
    lastLagMs: clips.at(-1)?.lagMs ?? null,
    rtf: rtf(clips),
    recentRtf: rtf(clips.slice(-3)),
    observations: clips.length,
  }
}
