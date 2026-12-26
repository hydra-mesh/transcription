import { plan, series5 } from './series5.js'
import { joinClips, order } from '../windows.js'
import { score } from '../score.js'

/** Find a control on the series page. */
const el = (id) => document.getElementById(id)
const fifth = document.documentElement.dataset.series === '5'
const key = fifth ? 'hydra.series5.v1' : 'hydra.series4.v1'
let report, controller

/** Keep only the latest diagnostic checkpoint, including incomplete attempts. */
function render(message) {
  el('status').textContent = message
  el('save').disabled = false
  el('rows').replaceChildren()
  for (const row of report.attempts) {
    const item = document.createElement('li')
    item.textContent =
      (fifth
        ? row.optimizations +
          ' · timestamps ' +
          (row.timestamps ? 'on' : 'off') +
          ' · ' +
          row.sequence[0].toUpperCase() +
          ' first'
        : row.order) +
      ' · ' +
      row.status +
      (row.error ? ' · ' + row.error : '')
    for (const c of row.clips) {
      if (fifth && c.status !== 'completed') continue
      item.textContent +=
        ' · ' +
        c.language.toUpperCase() +
        ' RTF ' +
        c.rtf.toFixed(3) +
        ' / WER ' +
        (c.wer * 100).toFixed(1) +
        '%'
    }
    el('rows').append(item)
  }
  const json = JSON.stringify(report, null, 2)
  el('details').textContent = json
  try {
    sessionStorage.setItem(key, json)
  } catch {
    /* Export still works in memory. */
  }
}

/** Restore partial metrics after a reload without starting a download. */
function recover() {
  try {
    report = JSON.parse(sessionStorage.getItem(key))
    if (!report) return
    if (report.status === 'running') {
      report.status = 'interrupted'
      for (const row of report.attempts)
        if (row.status === 'running') {
          row.status = 'interrupted'
          for (const clip of row.clips)
            if (clip.status === 'running') clip.status = 'interrupted'
        }
    }
    render('Previous run · ' + report.status + ' · export before restarting')
  } catch {
    report = null
  }
}

/** Reproduce the two series 3 joined windows from the six verified WAVs. */
async function windows(signal) {
  const manifest = await (await fetch('../test.json', { signal })).json()
  const ctx = new OfflineAudioContext(1, 1, 16000)
  const clips = []
  for (const i of order('joined')) {
    const clip = manifest[i]
    const bytes = await (
      await fetch('../' + clip.id + '.wav', { signal })
    ).arrayBuffer()
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
    if (
      Array.from(digest, (x) => x.toString(16).padStart(2, '0')).join('') !==
      clip.sha256
    )
      throw Error('Audio checksum mismatch')
    clip.pcm = (await ctx.decodeAudioData(bytes)).getChannelData(0)
    clips.push(clip)
  }
  return joinClips(clips)
}

/** Route one worker request, including the decoder-only diagnostic protocol. */
function request(worker, message, row, signal, isolated = false) {
  signal.throwIfAborted()
  return new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => finish(null, Error('15 minute timeout')),
      900000,
    )
    /** Settle this call once and remove listeners before sending more audio. */
    function finish(data, error) {
      clearTimeout(timer)
      signal.removeEventListener('abort', cancel)
      worker.onmessage = worker.onerror = worker.onmessageerror = null
      if (error) reject(error)
      else resolve(data)
    }
    /** Release the caller even if the worker has stalled. */
    function cancel() {
      finish(null, signal.reason)
    }
    signal.addEventListener('abort', cancel, { once: true })
    worker.onerror = (e) => finish(null, Error(e.message || 'Worker failed'))
    worker.onmessageerror = () => finish(null, Error('Invalid worker message'))
    worker.onmessage = ({ data }) => {
      if (isolated ? !data.done : 'progress' in data) {
        row.lastProgress = data
        render(
          (fifth
            ? 'Session ' + row.session + '/' + report.plan.length
            : row.order) +
            ' · ' +
            (data.progress || data.stage),
        )
      } else finish(data)
    }
    worker.postMessage(message)
  })
}

/** Stop at the first successful load. Inference failures stay distinct from load failures. */
async function attempt(order, clips, signal) {
  const isolated = order === 'decoder-only'
  const row = { order, status: 'running', stage: 'load', clips: [] }
  report.attempts.push(row)
  render('Starting ' + order)
  let worker
  try {
    worker = new Worker(isolated ? './diagnose.js' : './fp16-worker.js', {
      type: 'module',
    })
    row.load = await request(
      worker,
      isolated
        ? { backend: 'webgpu', method: 'stream', optimizations: 'disabled' }
        : { threads: 1, optimizations: 'disabled', order },
      row,
      signal,
      isolated,
    )
    if (row.load.error) throw Error(row.load.error)
    if (isolated) return (row.status = 'decoder loaded only')
    for (const { id, language, reference, pcm } of clips) {
      row.stage = 'inference-' + language
      render('Transcribing ' + language.toUpperCase())
      const result = await request(worker, { pcm, language }, row, signal)
      if (result.error) throw Error(result.error)
      const { value, ms, submissions } = result
      if (!value?.trim() || !(submissions > 0) || !(ms > 0))
        throw Error('Missing transcript, timing or WebGPU dispatch')
      const metrics = score(reference, value)
      const seconds = pcm.length / 16000
      row.clips.push({
        id,
        language,
        seconds,
        ms,
        submissions,
        rtf: ms / 1000 / seconds,
        ...metrics,
        wer: metrics.wordErrors / metrics.words,
      })
    }
    return (row.status = 'completed')
  } catch (error) {
    row.error = String(error)
      .replace(/https?:[^\s]+/g, '[url]')
      .slice(0, 600)
    if (signal.aborted) return (row.status = 'stopped')
    if (row.load?.stage === 'unsupported') return (row.status = 'unsupported')
    return (row.status =
      row.stage === 'load' ? 'load failed' : 'inference failed')
  } finally {
    worker?.terminate()
    render(row.status)
  }
}

/** Run ordered alternatives serially, never holding two pipelines at once. */
async function start() {
  controller = new AbortController()
  const { signal } = controller
  el('start').disabled = true
  el('stop').disabled = false
  report = {
    series: fifth ? 5 : 4,
    plan: fifth ? plan() : undefined,
    runtime: 'Transformers.js 4.3.1 · ONNX Runtime Web',
    revision: '3b6257ad5e67aa523c7c07f4fea04d445eecc4a6',
    optimizations: fifth ? undefined : 'disabled',
    threads: 1,
    model: 'large-v3',
    precision: 'fp16',
    backend: 'webgpu',
    isolated: crossOriginIsolated,
    browser: navigator.userAgent,
    status: 'running',
    attempts: [],
  }
  render('Checking audio')
  try {
    const clips = await windows(signal)
    if (fifth)
      report.status = await series5(clips, signal, report, render, request)
    else
      for (const mode of ['decoder-first', 'encoder-first', 'decoder-only']) {
        signal.throwIfAborted()
        const status = await attempt(mode, clips, signal)
        if (status !== 'load failed' || mode === 'decoder-only') {
          report.status = status
          break
        }
      }
  } catch (error) {
    report.status = signal.aborted ? 'stopped' : 'fixture failed'
    report.error = String(error)
  } finally {
    el('start').disabled = false
    el('stop').disabled = true
    render(
      report.status +
        (fifth
          ? ' · JSON download requested. Use Export JSON if needed.'
          : ' · export JSON'),
    )
    if (fifth) save()
  }
}

/** Export a single file even if the run stopped before inference. */
function save() {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
  )
  link.download = fifth ? 'whisper-series-5.json' : 'whisper-series-4.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
el('start').onclick = start
el('stop').onclick = () => controller.abort()
el('save').onclick = save
recover()
