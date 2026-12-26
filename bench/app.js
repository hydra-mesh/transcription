import { observation } from './observations.js'
import {
  windowProfiles,
  laptopProfiles,
  precisionProfiles,
  replayCandidate,
  replayProfile,
} from './suite.js?v=3'
import { compete } from './competition.js'
import { order, joinClips, matchLevel } from './windows.js?v=2'
import { score } from './score.js'
const el = (id) => document.getElementById(id)
const status = (t) => (el('status').textContent = t)
const results = []
let worker,
  abort,
  exportRows = results
const settings = () =>
  Object.fromEntries(
    [...document.querySelectorAll('#custom select, #load, #decoding')].map(
      (s) => [s.id, s.value],
    ),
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
      const redirect = new URL(location.href)
      redirect.searchParams.set('attempted', '1')
      location.replace(redirect)
      return
    } catch (e) {
      status('Isolation unavailable · ' + e)
      el('start').disabled = false
    }
  }
  if (crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined') {
    el('threads').value = '4'
    el('mode').value = 'joined'
    el('planBox').hidden = false
    el('plan').value = 'suite'
  } else box.append(' Isolation unavailable. Single thread only.')
}
await isolation()
const isolated = crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'
const cpuThreads = isolated
  ? Math.min(4, navigator.hardwareConcurrency || 4)
  : 1
if (parallel) {
  el('planBox').hidden = false
  el('plan').querySelector('[value=suite]').disabled = !isolated
  if (new URL(location.href).searchParams.get('series') === '2')
    el('plan').value = 'precision'
  if (new URL(location.href).searchParams.get('series') === '3')
    el('plan').value = 'windows'
}
function profilesFor(opts) {
  if (el('plan').value === 'windows') return windowProfiles(cpuThreads)
  if (el('plan').value === 'precision') return precisionProfiles(cpuThreads)
  return el('plan').value === 'suite' ? laptopProfiles(opts.load) : [opts]
}
function precision(dtype) {
  return (
    typeof dtype === 'string'
      ? dtype
      : dtype.encoder_model + ' → ' + dtype.decoder_model_merged
  ).toUpperCase()
}
function profileLabel(o) {
  return [
    o.model,
    o.device === 'wasm'
      ? 'CPU / WASM'
      : o.device === 'webgpu'
        ? 'WebGPU'
        : o.device,
    precision(o.dtype),
    o.engine === 'wrapper' ? 'auto' : o.threads + ' threads',
    o.series === 3 ? o.mode : '',
  ]
    .filter(Boolean)
    .join(' · ')
}
function refresh() {
  const suite = el('plan').value !== 'single'
  const second = el('plan').value === 'precision'
  const third = el('plan').value === 'windows'
  el('third').hidden = !third
  el('joinedHint').hidden = third
  el('custom').hidden = suite
  el('suite').hidden = !suite
  el('second').hidden = !second
  el('loadBox').hidden = second || third
  el('manualHint').hidden = second || third
  el('size').textContent = third
    ? 'About 6.25 GB of distinct weights. Allow extra RAM for loading.'
    : second
      ? 'About 5.39 GB of distinct weights including the LLM.'
      : 'About 3.67 GB of distinct weights.'
  el('start').textContent = third
    ? 'Start series 3'
    : second
      ? 'Start series 2'
      : suite
        ? 'Start 5 tests'
        : 'Start benchmark'
  if (suite) {
    el('queue').replaceChildren(
      ...profilesFor(settings()).map((o) => {
        const li = document.createElement('li')
        li.textContent = profileLabel(o)
        return li
      }),
    )
  }
  const { engine, model, dtype } = settings()
  const cpp = engine === 'cpp',
    wrapper = engine === 'wrapper'
  if (wrapper) {
    el('device').value = 'auto'
    el('model').value = 'large-v3-turbo'
  }
  el('timeBox').hidden = suite || cpp || wrapper
  for (const opt of Array.from(el('dtype').options).slice(3))
    opt.disabled = wrapper || cpp
  if (wrapper && el('dtype').selectedIndex > 2) el('dtype').value = 'q8'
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
      : {
          fp16: full ? 3090 : 1619,
          q4f16: full ? 980 : 563,
          q4: full ? 1222 : 759,
          'fp16:q4f16': full ? 1884 : 1468,
          'q4f16:fp16': full ? 2185 : 714,
        }[el('dtype').value]
  el('info').textContent = suite
    ? second || third
      ? (isolated ? 'Isolated' : 'Single thread') +
        ' · ' +
        cpuThreads +
        ' WASM thread(s) · WebGPU and shader-f16 checked before loading'
      : 'Isolated · WebGPU checked on test 5'
    : (size ? '≈ ' + size + ' MB weights' : 'Q4 size unverified') +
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
el('start').disabled = false
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
async function prepare(mode, signal) {
  const extended = ['paired', 'balanced', 'individual'].includes(mode)
  const manifest = await (
    await fetch(extended ? 'paired.json' : 'test.json', {
      cache: 'no-store',
      signal,
    })
  ).json()
  let clips = extended ? manifest.flat() : order(mode).map((i) => manifest[i])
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
    if (mode === 'balanced') f.pcm = matchLevel(f.pcm)
  }
  if (mode === 'paired' || mode === 'balanced')
    return manifest.map((group) => joinClips(group, [group[0].language])[0])
  if (mode === 'joined') clips = joinClips(clips)
  return clips
}
async function runProfile(opts, clips, signal, step) {
  const update = (text) => status(step + text)
  let stage = 'load'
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
    logicalProcessors: navigator.hardwareConcurrency,
    clips: [],
  }

  let received = () => null
  function notify() {
    const detail = observation(
      opts,
      report.clips,
      report.status ?? stage,
      received(),
    )
    window.dispatchEvent(new CustomEvent('hydra:whisper', { detail }))
  }
  const heartbeat = setInterval(notify, 2000)
  function ask(data) {
    signal.throwIfAborted()
    return new Promise((resolve, reject) => {
      let timer
      const finish = (error, result) => {
        clearTimeout(timer)
        signal.removeEventListener('abort', cancel)
        if (error) reject(error)
        else resolve(result)
      }
      const cancel = () => finish(Error('Cancelled'))
      const resetTimer = () => {
        clearTimeout(timer)
        timer = setTimeout(
          () => finish(Error('No worker response for 10 minutes')),
          600000,
        )
      }
      signal.addEventListener('abort', cancel, { once: true })
      worker.onerror = (e) => finish(Error(e.message))
      worker.onmessageerror = () => finish(Error('Invalid worker response'))
      worker.onmessage = ({ data }) => {
        if ('progress' in data) {
          resetTimer()
          update('Loading ' + data.progress)
          return
        }
        if (data.webnn) report.webnn = data.webnn
        if (data.gpuFeatures) report.gpuFeatures = data.gpuFeatures
        finish(data.error ? Error(data.error) : null, data)
      }
      resetTimer()
      try {
        worker.postMessage(data)
      } catch (e) {
        finish(e)
      }
    })
  }
  try {
    signal.throwIfAborted()
    if (opts.mode === 'preflight') {
      report.status = 'untested'
      report.externalDataBytes = [2547875840, 3626086400]
      report.reason =
        'FP32 skipped · both external files exceed the 2 GiB loader budget'
      return report
    }
    if (opts.device === 'auto' && opts.engine !== 'wrapper') {
      const adapter = await navigator.gpu?.requestAdapter()
      opts.device =
        adapter && !adapter.info?.isFallbackAdapter ? 'webgpu' : 'wasm'
    }
    update('Loading model and runtime…')
    worker = new Worker(
      parallel ? './parallel/worker.js?v=9' : './worker.js?v=9',
      {
        type: 'module',
      },
    )
    const load = await ask(opts)
    Object.assign(report, load.value, { loadMs: load.ms })
    report.configuredThreads = opts.engine === 'wrapper' ? null : opts.threads
    const underLoad = opts.mode === 'joined-paced'
    const paced =
      opts.mode === 'stream' || underLoad || opts.mode === 'split-paced'
    async function measure() {
      stage = 'replay'
      const start = performance.now()
      let audio = 0,
        elapsed = 0
      const count =
        clips.length * (paced && opts.mode !== 'split-paced' ? 4 : 1)
      if (paced) {
        const total =
          (clips.reduce((n, c) => n + c.pcm.length / 16000, 0) * count) /
          clips.length
        received = () => Math.min(total, (performance.now() - start) / 1000)
      }
      for (let i = 0; i < count; i++) {
        signal.throwIfAborted()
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
        update(
          'Clip ' + (i + 1) + ' / ' + count + ' · ' + report.provider + cache,
        )
        if (paced)
          while (performance.now() - start < audio * 1000) {
            signal.throwIfAborted()
            await wait(30)
          }
        signal.throwIfAborted()
        stage = language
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
          llmCycles: report.llmCycles,
          endMs,
          ...score(reference, value),
        })
        report.rtf = elapsed / (audio * 1000)
        notify()
        el('details').textContent = JSON.stringify(report, null, 2)
        if (paced) report.maxLagMs = Math.max(report.maxLagMs || 0, lagMs)
        if (lagMs > 60000) throw Error('Stopped at 60 s backlog limit')
      }
    }
    if (underLoad) {
      stage = 'LLM'
      update('Warming up SmolLM2 on CPU…')
      await compete('./parallel/load.js?hub', signal, report, measure)
    } else await measure()
    const count = report.clips.length
    const cells = [
      opts.engine +
        ' / ' +
        opts.model +
        ' / ' +
        opts.device +
        ' / ' +
        precision(opts.dtype) +
        ' / ' +
        (opts.engine === 'wrapper' ? 'auto' : opts.threads + 'T') +
        ' / ' +
        opts.mode +
        ' / ' +
        opts.load +
        (opts.decoding ? ' / ' + opts.decoding : ''),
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

    report.status = 'completed'
  } catch (e) {
    const unsupported =
      /WebNN unavailable|No non-fallback WebGPU adapter|Missing shader-f16/.test(
        e.message,
      )
    report.status = signal.aborted
      ? 'cancelled'
      : unsupported
        ? 'unsupported'
        : 'failed'
    report.stage = stage
    report.reason = signal.aborted
      ? 'cancelled'
      : /WebNN unavailable/.test(e.message)
        ? 'WebNN unavailable for requested target'
        : /No WebNN dispatch/.test(e.message)
          ? 'No WebNN dispatch observed'
          : /Missing shader-f16/.test(e.message)
            ? 'Missing shader-f16'
            : /Concurrent LLM/.test(e.message)
              ? 'LLM load or generation failed'
              : /60 s backlog/.test(e.message)
                ? 'Backlog exceeded 60 seconds'
                : /No non-fallback WebGPU adapter/.test(e.message)
                  ? 'WebGPU unavailable'
                  : /10 minutes/.test(e.message)
                    ? 'worker timeout'
                    : stage === 'load'
                      ? 'model or runtime load failed'
                      : 'inference failed'
    const row = el('rows').insertRow()
    row.insertCell().textContent = profileLabel(opts)
    const error = row.insertCell()
    error.colSpan = 5
    error.textContent = signal.aborted ? 'Cancelled' : String(e)
  } finally {
    clearInterval(heartbeat)
    notify()
    worker?.terminate()
    worker = null
    results.push(report)
    el('details').textContent = JSON.stringify(report, null, 2)
  }
  return report
}
async function benchmark() {
  const opts = settings()
  if (opts.engine !== 'direct') delete opts.decoding
  if (opts.dtype.includes(':')) {
    const [encoder_model, decoder_model_merged] = opts.dtype.split(':')
    opts.dtype = { encoder_model, decoder_model_merged }
  }
  opts.threads = Number(opts.threads)
  const suite = el('plan').value !== 'single'
  const second = el('plan').value === 'precision'
  const profiles = profilesFor(opts)
  const signal = (abort = new AbortController()).signal
  const controls = [
    ...document.querySelectorAll('select,#start,#save,#remove'),
  ].filter((c) => !c.disabled)
  for (const control of controls) control.disabled = true
  el('cancel').disabled = false
  const batch = []
  const screenCount = profiles.length
  try {
    if (suite) refresh()
    status('Preparing public test clips…')
    const third = profiles[0].series === 3
    const clips = await prepare(third ? 'split' : profiles[0].mode, signal)
    const joined = third ? joinClips(clips) : clips
    for (const [i, profile] of profiles.entries()) {
      signal.throwIfAborted()
      const item = suite
        ? el('queue').querySelectorAll('li:not(.skipped)')[i]
        : null
      const name =
        profileLabel(profile) +
        (profile.mode === 'joined-paced' ? ' · paced + LLM' : '')
      if (item) item.textContent = name + ' · running'
      const controller = new AbortController()
      const cancel = () => controller.abort()
      signal.addEventListener('abort', cancel, { once: true })
      const report = await runProfile(
        profile,
        profile.mode === 'joined' ? joined : clips,
        controller.signal,
        suite ? i + 1 + '/' + profiles.length + ' · ' + name + ' · ' : '',
      )
      signal.removeEventListener('abort', cancel)
      controller.abort()
      batch.push(report)
      if (item)
        item.textContent =
          name + ' · ' + (report.reason || 'RTF ' + report.rtf.toFixed(3))
      signal.throwIfAborted()
      if (second && i === screenCount - 1) {
        for (const device of ['wasm', 'webgpu']) {
          const candidate = replayCandidate(batch, device)
          const li = document.createElement('li')
          if (candidate) {
            const next = replayProfile(candidate)
            profiles.push(next)
            li.textContent = profileLabel(next) + ' · paced + LLM'
          } else {
            li.className = 'skipped'
            li.textContent =
              device +
              ' · replay skipped (no usable result faster than realtime in both languages)'
          }
          el('queue').append(li)
        }
      }
      if (i + 1 < profiles.length) await wait(1000)
    }
    const completed = batch.filter((r) => r.status === 'completed').length
    status(
      completed +
        '/' +
        batch.length +
        ' completed · workers released' +
        (suite ? ' · JSON ready' : ''),
    )
    if (suite) download(batch)
  } catch (e) {
    status(signal.aborted ? 'Cancelled · remaining tests stopped' : String(e))
  } finally {
    if (batch.length) exportRows = suite ? batch : results
    for (const control of controls) control.disabled = false
    el('save').disabled = !exportRows.length
    el('cancel').disabled = true
    abort = null
  }
}
el('start').onclick = benchmark
el('cancel').onclick = () => abort?.abort()
el('save').onclick = () => download(exportRows)
function download(rows) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(rows, null, 2)], { type: 'application/json' }),
  )
  link.download =
    rows[0]?.series === 3 ? 'whisper-series-3.json' : 'whisper-benchmark.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
