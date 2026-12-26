import { joinClips, order } from '../windows.js'
/** Look up a series control. */
const el = (id) => document.getElementById(id)
const key = 'hydra.series6.v1'
let report, controller

/** Keep only the newest local checkpoint. */
function render(message) {
  el('status').textContent = message
  el('save').disabled = false
  el('rows').replaceChildren()
  let count = 0
  for (const [name, label] of [
    ['cpuHidden', 'CPU encoder output'],
    ['fixedMel', 'GPU encoder · CPU features'],
    ['browserMel', 'GPU encoder · browser features'],
  ]) {
    const row = report[name]
    const n = row?.steps.length ?? 0
    count += n
    const item = document.createElement('li')
    item.textContent =
      label +
      ' · ' +
      n +
      '/92' +
      (row?.firstDifferentWinner
        ? ' · first raw winner change at ' + row.firstDifferentWinner
        : '')
    el('rows').append(item)
  }
  el('steps').value = count
  el('text').textContent = report.free?.text || report.error || ''
  const json = JSON.stringify(report)
  if (el('details').parentElement.open)
    el('details').textContent = JSON.stringify(report, null, 2)
  try {
    sessionStorage.setItem(key, json)
  } catch {
    /* Manual export remains available. */
  }
}

/** Download only diagnostics and public text, never raw tensors. */
function save() {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
  )
  a.download = 'whisper-series-6.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

/** Rebuild the series 5 Dutch window using its original sources and gain. */
async function audio(signal) {
  const manifest = await (await fetch('../test.json', { signal })).json()
  const ctx = new OfflineAudioContext(1, 1, 16000)
  const clips = []
  for (const i of order('joined')) {
    const clip = manifest[i]
    if (clip.language !== 'nl') continue
    const buf = await (
      await fetch('../' + clip.id + '.wav', { signal })
    ).arrayBuffer()
    const digest = await crypto.subtle.digest('SHA-256', buf)
    if (
      Array.from(new Uint8Array(digest), (n) =>
        n.toString(16).padStart(2, '0'),
      ).join('') !== clip.sha256
    )
      throw Error('Incorrect fixture')
    clip.pcm = (await ctx.decodeAudioData(buf)).getChannelData(0)
    clips.push(clip)
  }
  return joinClips(clips, ['nl'])[0]
}

/** Keep all completed stages even on timeout, GPU failure or cancellation. */
async function start() {
  controller = new AbortController()
  const { signal } = controller
  report = {
    series: 6,
    status: 'running',
    browser: navigator.userAgent,
    isolated: crossOriginIsolated,
    model: 'large-v3',
    precision: 'fp16',
    backend: 'webgpu',
    optimizations: 'disabled',
    timestamps: false,
    language: 'nl',
  }
  el('start').disabled = true
  el('stop').disabled = false
  render('Checking audio')
  let worker
  const timer = setTimeout(() => controller.abort('timeout'), 15 * 60 * 1000)
  try {
    const { pcm, id } = await audio(signal)
    signal.throwIfAborted()
    report.id = id
    worker = new Worker('./trace.js', { type: 'module' })
    await new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason), {
        once: true,
      })
      worker.onerror = (e) => reject(Error(e.message || 'Worker failed'))
      worker.onmessageerror = () => reject(Error('Message error'))
      worker.onmessage = ({ data }) => {
        if (data.done) {
          Object.assign(report, data)
          resolve()
          return
        }
        if (data.patch) Object.assign(report, data.patch)
        if (data.graphs) report.loader = data
        report.lastStage = data.progress
        render(data.progress)
      }
      worker.postMessage({ id, pcm }, [pcm.buffer])
    })
  } catch (e) {
    report.status = signal.aborted ? String(signal.reason) : 'failed'
    report.error = String(e).slice(0, 600)
  } finally {
    worker?.terminate()
    clearTimeout(timer)
    el('start').disabled = false
    el('stop').disabled = true
    render(report.status + ' · check downloads or use Export JSON')
    save()
  }
}
el('start').onclick = start
el('stop').onclick = () => controller.abort('stopped')
el('save').onclick = save
el('details').parentElement.ontoggle = () => {
  if (report) el('details').textContent = JSON.stringify(report, null, 2)
}
try {
  report = JSON.parse(sessionStorage.getItem(key))
  if (report) {
    if (report.status === 'running') report.status = 'interrupted'
    render('Previous run · ' + report.status + ' · export before restarting')
  }
} catch {
  report = null
}
