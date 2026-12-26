import { score } from '../score.js'

/** Vary one factor at a time relative to the original NL-first session. */
export function plan() {
  return [
    ['disabled', true, 'nl'],
    ['disabled', true, 'en'],
    ['disabled', false, 'nl'],
    ['disabled', false, 'en'],
    ['basic', true, 'nl'],
    ['all', true, 'nl'],
  ].map(([optimizations, timestamps, first], i) => {
    const pair = first === 'nl' ? ['nl', 'en'] : ['en', 'nl']
    return {
      session: i + 1,
      optimizations,
      timestamps,
      sequence: [...pair, ...pair],
    }
  })
}

/** Create fresh model state per condition. Never reuse failed sessions. */
async function session(condition, clips, signal, report, render, request) {
  const row = {
    ...condition,
    order: 'decoder-first',
    status: 'running',
    stage: 'load',
    clips: [],
  }
  report.attempts.push(row)
  const label = 'Session ' + row.session + '/' + report.plan.length
  render(label + ' · loading')
  let worker
  try {
    worker = new Worker('./fp16-worker.js?v=5', { type: 'module' })
    row.load = await request(
      worker,
      { order: row.order, threads: 1, optimizations: row.optimizations },
      row,
      signal,
    )
    if (row.load.error) throw Error(row.load.error)
    row.stage = 'inference'
    for (const [index, language] of row.sequence.entries()) {
      const { id, pcm, reference } = clips.find((c) => c.language === language)
      const seconds = pcm.length / 16000
      const clip = {
        position: index + 1,
        repeat: Math.floor(index / 2) + 1,
        firstInSession: index === 0,
        id,
        language,
        seconds,
        reference,
        timestamps: row.timestamps,
        status: 'running',
      }
      row.clips.push(clip)
      render(
        label + ' · ' + language.toUpperCase() + ' · ' + clip.position + '/4',
      )
      const result = await request(
        worker,
        { pcm, language, timestamps: row.timestamps, details: true },
        row,
        signal,
      )
      if (result.error) throw Error(result.error)
      const { value, ms, submissions } = result
      if (typeof value !== 'string' || result.timestamps !== row.timestamps)
        throw Error('Missing transcript or timestamp setting mismatch')
      Object.assign(clip, {
        transcript: value,
        segments: result.segments,
        ms,
        submissions,
      })
      if (!(submissions > 0) || !(ms > 0))
        throw Error('Missing timing or GPU activity')
      const metrics = score(reference, value)
      Object.assign(clip, metrics, {
        wer: metrics.wordErrors / metrics.words,
        rtf: ms / 1000 / seconds,
        status: 'completed',
      })
      render(label + ' · scored ' + clip.position + '/4')
    }
    row.status = 'completed'
  } catch (error) {
    row.status = signal.aborted
      ? 'stopped'
      : row.load?.stage === 'unsupported'
        ? 'unsupported'
        : row.stage + ' failed'
    row.error = String(error)
      .replace(/https?:[^\s]+/g, '[url]')
      .slice(0, 600)
    const last = row.clips.at(-1)
    if (last?.status === 'running') last.status = row.status
  } finally {
    worker?.terminate()
    render(label + ' · ' + row.status)
  }
  return row.status
}

/** Preserve completed tests if a higher optimization level cannot load. */
export async function series5(clips, signal, report, render, request) {
  for (const condition of report.plan) {
    signal.throwIfAborted()
    const status = await session(
      condition,
      clips,
      signal,
      report,
      render,
      request,
    )
    if (status === 'unsupported' || status === 'stopped') return status
  }
  return report.attempts.every((r) => r.status === 'completed')
    ? 'completed'
    : 'finished with errors'
}
