import { order, joinClips } from './windows.js'
import { score } from './score.js'
const el = (id) => document.getElementById(id)
const status = (t) => (el('status').textContent = t)
const results = []
let worker, abort
const settings = () =>
  Object.fromEntries(
    [...document.querySelectorAll('select')].map((s) => [s.id, s.value]),
  )
const parallel = location.pathname.includes('/parallel/')
async function isolation() {
  const box = el('parallel')
  if (!parallel) {
    box.innerHTML =
      '<a href="parallel/">Try multiple WASM threads</a> · Uses a service worker only on the parallel test page. Export results before switching.'
    return
  }
  box.innerHTML =
    '<a href="./">Standard mode</a> · <button id="remove">Remove test service worker</button>'
  el('remove').onclick = async () => {
    const scope = new URL('parallel/', document.baseURI).href
    for (const reg of (await navigator.serviceWorker?.getRegistrations()) || [])
      if (reg.scope === scope) await reg.unregister()
    location.replace(document.baseURI)
  }
  if (
    !crossOriginIsolated &&
    !navigator.serviceWorker?.controller &&
    !location.search.includes('attempted')
  ) {
    el('start').disabled = true
    try {
      await navigator.serviceWorker.register('./parallel/isolate.js', {
        scope: './parallel/',
      })
      await Promise.race([
        navigator.serviceWorker.ready,
        new Promise((_, reject) =>
          setTimeout(() => reject(Error('Activation timeout')), 10000),
        ),
      ])
      location.replace(location.pathname + '?attempted')
      return
    } catch (e) {
      status('Isolation unavailable · ' + e)
      el('start').disabled = false
    }
  }
  if (crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined') {
    el('threads').value = '4'
    el('mode').value = 'joined'
  } else box.append(' Isolation unavailable. Single thread only.')
}
await isolation()
function refresh() {
  const { engine, model, dtype } = settings()
  const cpp = engine === 'cpp',
    wrapper = engine === 'wrapper'
  if (wrapper) {
    el('device').value = 'auto'
    el('model').value = 'large-v3-turbo'
  }
  if (cpp) el('dtype').value = 'q5_0'
  else if (dtype === 'q5_0') el('dtype').value = 'q8'
  el('dtype').options[2].disabled = !cpp
  el('dtype').disabled = cpp
  el('model').disabled = el('device').disabled = wrapper
  el('threads').disabled =
    wrapper || !crossOriginIsolated || typeof SharedArrayBuffer === 'undefined'
  const full = !wrapper && model === 'large-v3'
  const size = cpp
    ? full
      ? 1081
      : 574
    : el('dtype').value === 'q8'
      ? full
        ? 1822
        : 1085
      : null
  el('info').textContent =
    (size ? '≈ ' + size + ' MB weights' : 'Q4 size unverified') +
    ' · ' +
    (crossOriginIsolated ? 'Isolated' : 'No isolation · single thread') +
    ' · ' +
    (navigator.gpu
      ? 'WebGPU API present, adapter checked on start'
      : 'No WebGPU API') +
    (wrapper ? ' · automatic fallback and revision, backend unverified' : '')
}
document.querySelectorAll('select').forEach((s) => (s.onchange = refresh))
refresh()
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
async function benchmark() {
  const opts = settings()
  opts.threads = Number(opts.threads)
  const versions = {
    direct: 'Transformers.js 4.3.1 / ORT Web 1.31.0-dev.20260914-8d85527a0',
    wrapper: 'browser-whisper 2.0.0',
    cpp: '@fugood/node-whisper-wasm 1.2.0-rc.3',
  }
  const report = {
    ...opts,
    runtime: versions[opts.engine],
    browser: navigator.userAgent,
    isolated: crossOriginIsolated,
    clips: [],
  }
  const signal = (abort = new AbortController()).signal
  function ask(data) {
    return new Promise((resolve, reject) => {
      const cancel = () => reject(Error('Cancelled'))
      signal.addEventListener('abort', cancel, { once: true })
      worker.onerror = (e) => reject(Error(e.message))
      worker.onmessage = ({ data }) => {
        if ('progress' in data) return status('Loading ' + data.progress)
        signal.removeEventListener('abort', cancel)
        if (data.error) reject(Error(data.error))
        else resolve(data)
      }
      worker.postMessage(data)
    })
  }
  el('start').disabled = true
  el('cancel').disabled = false
  try {
    status('Preparing public test clips…')
    const manifest = await (
      await fetch('test.json', { cache: 'no-store', signal })
    ).json()
    let clips = order(opts.mode).map((i) => manifest[i])
    const ctx = new OfflineAudioContext(1, 1, 16000)
    for (const f of clips) {
      const bytes = await (
        await fetch(f.id + '.wav', { cache: 'no-store', signal })
      ).arrayBuffer()
      const hash = await crypto.subtle.digest('SHA-256', bytes)
      if (
        Array.from(new Uint8Array(hash), (x) =>
          x.toString(16).padStart(2, '0'),
        ).join('') !== f.sha256
      )
        throw Error('Fixture integrity failure')
      f.pcm = (await ctx.decodeAudioData(bytes)).getChannelData(0)
    }
    if (opts.mode === 'joined') clips = joinClips(clips)
    signal.throwIfAborted()
    if (opts.device === 'auto' && opts.engine !== 'wrapper') {
      const adapter = await navigator.gpu?.requestAdapter()
      opts.device =
        adapter && !adapter.info?.isFallbackAdapter ? 'webgpu' : 'wasm'
    }
    status('Loading model and runtime…')
    worker = new Worker(parallel ? './parallel/worker.js' : './worker.js', {
      type: 'module',
    })
    const load = await ask(opts)
    Object.assign(report, load.value, { loadMs: load.ms })
    report.configuredThreads = opts.engine === 'wrapper' ? null : opts.threads
    const paced = opts.mode === 'stream'
    const start = performance.now()
    let audio = 0,
      elapsed = 0
    const count = clips.length * (paced ? 4 : 1)
    for (let i = 0; i < count; i++) {
      const { id, language, reference, pcm } = clips[i % clips.length]
      const seconds = pcm.length / 16000
      audio += seconds
      const cache =
        report.graphsBefore != null
          ? ' · cached graphs before/after load ' +
            report.graphsBefore +
            '/2 → ' +
            report.graphsAfter +
            '/2'
          : report.cacheHit == null
            ? ' · cache unknown'
            : report.cacheHit
              ? ' · cache hit'
              : ' · cache miss'
      status(
        'Clip ' + (i + 1) + ' / ' + count + ' · ' + report.provider + cache,
      )
      if (paced)
        while (performance.now() - start < audio * 1000) {
          signal.throwIfAborted()
          await wait(30)
        }
      signal.throwIfAborted()
      const { value, ms } = await ask({ pcm, language })
      elapsed += ms
      const endMs = performance.now() - start
      const lagMs = paced ? endMs - audio * 1000 : null
      report.clips.push({
        id,
        language,
        seconds,
        ms,
        lagMs,
        endMs,
        ...score(reference, value),
      })
      report.rtf = elapsed / (audio * 1000)
      el('details').textContent = JSON.stringify(report, null, 2)
      if (lagMs > 60000) throw Error('Stopped at 60 s backlog limit')
    }
    const cells = [
      opts.engine +
        ' / ' +
        opts.model +
        ' / ' +
        opts.device +
        ' / ' +
        opts.dtype +
        ' / ' +
        (opts.engine === 'wrapper' ? 'auto' : opts.threads + 'T') +
        ' / ' +
        opts.mode +
        ' / ' +
        opts.load,
      (load.ms / 1000).toFixed(1) + ' s',
    ]
    for (const lang of ['nl', 'en']) {
      const rows = report.clips.filter((c) => c.language === lang)
      const sum = (k) => rows.reduce((a, c) => a + c[k], 0)
      report[lang] = {
        wer: sum('wordErrors') / sum('words'),
        cer: sum('charErrors') / sum('chars'),
      }
      cells.push((100 * report[lang].wer).toFixed(1) + '%')
    }
    if (paced)
      report.p95Ms = report.clips.map((c) => c.lagMs).sort((a, b) => a - b)[
        Math.ceil(0.95 * count) - 1
      ]
    cells.push(
      report.rtf.toFixed(2),
      paced ? (report.p95Ms / 1000).toFixed(1) + ' s' : '—',
    )
    const row = el('rows').insertRow()
    for (const c of cells) row.insertCell().textContent = c
    status('Finished · worker released')
    report.status = 'completed'
  } catch (e) {
    status(String(e))
    report.status = signal.aborted ? 'cancelled' : 'failed'
  } finally {
    worker?.terminate()
    results.push(report)
    el('details').textContent = JSON.stringify(report, null, 2)
    el('cancel').disabled = true
    el('save').disabled = el('start').disabled = false
  }
}
el('start').onclick = benchmark
el('cancel').onclick = () => {
  abort.abort()
  worker?.terminate()
}
el('save').onclick = () => {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(results, null, 2)], { type: 'application/json' }),
  )
  link.download = 'whisper-benchmark.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
