import { plans, median, scenarios } from './estimator.js'
const el = (id) => document.getElementById(id)
let report, controller
const status = (s) => (el('status').textContent = s)
const changed = () => {
  el('result').textContent = JSON.stringify(report, null, 2)
  window.dispatchEvent(
    new CustomEvent('hydra:benchmark', { detail: structuredClone(report) }),
  )
}
function save() {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
  )
  a.download = 'whisper-lab.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
function busy(value, decoder) {
  for (const id of [
    'go',
    'target',
    'precision',
    'diagnose',
    'device',
    'method',
    'optimizations',
  ])
    el(id).disabled = value
  el('save').disabled = value || !report
  el('stop').disabled = !value || decoder
  el('end').disabled = !value || !decoder
}
async function runWorker(file, payload, onMessage, signal, ms) {
  if (signal.aborted) return 'cancelled'
  return new Promise((resolve) => {
    let w
    const finish = (s) => {
      w?.terminate()
      signal.removeEventListener('abort', cancel)
      clearTimeout(timer)
      resolve(s)
    }
    const cancel = () => finish('cancelled')
    const timer = setTimeout(() => finish('deadline'), ms)
    signal.addEventListener('abort', cancel, { once: true })
    try {
      w = new Worker('./' + file, { type: 'module' })
      w.onerror = w.onmessageerror = () => finish('worker-error')
      w.onmessage = ({ data }) => {
        onMessage(data)
        if (data.done || data.error) finish(data.error ? 'failed' : 'complete')
      }
      w.postMessage(payload)
    } catch {
      finish('worker-error')
    }
  })
}
async function run(decoder) {
  if (controller) return
  controller = new AbortController()
  const { signal } = controller
  const start = performance.now()
  const budget = decoder ? 900000 : 60000
  const remaining = () => Math.max(0, budget - (performance.now() - start))
  const timer = setTimeout(() => controller?.abort('deadline'), budget)
  busy(true, decoder)
  let stop
  report =
    decoder && report
      ? report
      : {
          schema: 1,
          browser: navigator.userAgent,
          isolated: crossOriginIsolated,
          ort: '1.31.0-dev.20260914-8d85527a0',
          rows: [],
          monitor: [],
        }
  const log = decoder ? (s) => (el('diagnostic').textContent = s) : status
  try {
    if (decoder) {
      const opts = Object.fromEntries(
        ['backend', 'method', 'optimizations'].map((k) => [
          k,
          el(k === 'backend' ? 'device' : k).value,
        ]),
      )
      const data = { ...opts, events: [] }
      ;(report.diagnostics ??= []).push(data)
      log('Starting decoder…')
      data.status = await runWorker(
        'diagnose.js',
        opts,
        (d) => {
          log(d.error || d.stage + ' · ' + Math.round(d.received / 1e6) + ' MB')
          data.events.push(d)
          changed()
        },
        signal,
        budget,
      )
      log(
        data.status +
          ' · ' +
          (data.events.at(-1)?.error || data.events.at(-1)?.stage || 'startup'),
      )
      return
    }
    el('rows').replaceChildren()
    log('Checking this browser with device-profiler…')
    // Same-origin Hydra module. A missing profiler must not trigger unverified tests.
    const api = await Promise.race([
      import('/device-profiler/device-profiler.js'),
      new Promise((_, reject) =>
        signal.addEventListener('abort', () => reject(Error('aborted')), {
          once: true,
        }),
      ),
    ])
    const profile = await api.profileDevice({
      signal,
      timeBudgetMs: 2500,
      storage: false,
    })
    const caps = profile.capabilities
    report.device = {
      schema: profile.schemaVersion,
      version: profile.benchmarkVersion,
      status: profile.status,
      wasm: caps.wasm,
      webgpu: caps.webgpu,
      cpu: profile.cpu,
      gpu: profile.gpu,
      logicalProcessors: caps.logicalProcessors,
    }
    stop = api.monitorDevice(
      (update) => {
        if (report.monitor.length < 60) report.monitor.push(update)
      },
      { signal },
    )
    const threads =
      caps.wasm.threads && crossOriginIsolated
        ? Math.min(navigator.hardwareConcurrency || 1, 4)
        : 1
    const target = el('target').value
    const precision = el('precision').value
    report.requested = { target, precision }
    const list = plans(caps, threads)
      .filter(
        (o) =>
          precision === 'all' ||
          o.precision === precision ||
          (precision === 'half' && ['fp16', 'q4f16'].includes(o.precision)),
      )
      .filter((o) => target === 'all' || o.backend === target)
    report.rows = list.map((o) => ({ ...o, status: 'untested', stages: {} }))
    for (const [i, row] of report.rows.entries()) {
      if (signal.aborted || remaining() < 250) break
      const tr = el('rows').insertRow()
      const cells = [
        row.backend,
        row.precision,
        row.threads,
        '—',
        '—',
        'Starting',
      ].map((t) => {
        const cell = tr.insertCell()
        cell.textContent = t
        return cell
      })
      row.status = 'running'
      row.status = await runWorker(
        'probe-worker.js',
        list[i],
        (d) => {
          row.stage = d.stage
          if (d.metric) row.stages[d.stage] = d.metric
          if (d.error) row.error = d.error
          for (const [idx, k] of [
            [3, 'encoder'],
            [4, 'decoder'],
          ])
            if (row.stages[k])
              cells[idx].textContent =
                (row.stages[k].scale > 1 ? '≈ ' : '') +
                (median(row.stages[k].samples) * row.stages[k].scale).toFixed(
                  2,
                ) +
                ' ms'
          cells[5].textContent = d.stage || 'Finishing'
          log(
            i +
              1 +
              ' / ' +
              list.length +
              ' · ' +
              row.backend +
              ' ' +
              row.precision +
              ' · ' +
              (d.stage || 'finishing'),
          )
          changed()
        },
        signal,
        remaining(),
      )
      if (signal.reason === 'deadline' && row.status === 'cancelled')
        row.status = 'deadline'
      cells[5].textContent = row.status
      report.projections = scenarios(report.rows)
      changed()
    }
    report.elapsedMs = performance.now() - start
    report.status =
      signal.reason ||
      (!list.length
        ? 'no supported target'
        : report.rows.some((r) => r.status !== 'complete')
          ? 'partial'
          : 'complete')
    log(
      report.status +
        ' · ' +
        report.rows.filter((r) => r.status === 'complete').length +
        '/' +
        list.length +
        ' profiles · ' +
        (report.elapsedMs / 1000).toFixed(1) +
        ' s',
    )
  } catch (e) {
    report.status = signal.reason || 'profiler unavailable'
    log(report.status)
  } finally {
    stop?.()
    clearTimeout(timer)
    changed()
    const auto = signal.reason !== 'cancelled'
    controller = null
    busy(false, false)
    if (auto) save()
  }
}
el('go').onclick = () => run(false)
el('diagnose').onclick = () => run(true)
el('save').onclick = save
el('stop').onclick = el('end').onclick = () => controller?.abort('cancelled')
if (
  !crossOriginIsolated &&
  navigator.serviceWorker &&
  !navigator.serviceWorker.controller &&
  !location.search.includes('attempted')
) {
  busy(true, false)
  try {
    await navigator.serviceWorker.register('./isolate.js')
    await Promise.race([
      navigator.serviceWorker.ready,
      new Promise((_, reject) => setTimeout(reject, 8000)),
    ])
    location.replace('?attempted=1')
  } catch {
    busy(false, false)
  }
}
