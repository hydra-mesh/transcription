import { resolveSettings, version, revision } from './config/index.js'
import { order, joinClips, matchLevel } from '../windows.js'
import { digest } from './edits.js'
import {
  controls,
  recipes,
  rank,
  prioritize,
  series7Overrides,
} from './plan.js?v=2'

/** Find a control on the local benchmark page. */
const el = (id) => document.getElementById(id)
const storage = 'hydra.s7.2',
  limit = 3600000
let report,
  controller,
  start,
  spent,
  worker,
  cache,
  unavailable,
  active,
  verified

/** Store only serializable measurements. Never persist PCM or model activations. */
function render(status) {
  el('status').textContent = status
  el('save').disabled = false
  el('rows').replaceChildren()
  for (const [name, g] of Object.entries(report.groups)) {
    const li = document.createElement('li')
    const rows = Object.values(g.rows)
    const paired = report.screen?.find((x) => x.name === name)
    li.textContent =
      name +
      ' · ' +
      g.status +
      ' · ' +
      (g.load?.layers
        ? g.load.layers.length + ' probes'
        : rows.filter((r) => !r.error).length + ' transcripts') +
      (paired ? ' · mean WER ' + (paired.wer * 100).toFixed(1) + '%' : '') +
      (g.error ? ' · ' + g.error : '')
    el('rows').append(li)
  }
  if (controller) report.elapsedMs = elapsed()
  try {
    sessionStorage.setItem(storage, JSON.stringify(report))
  } catch {
    el('status').textContent += ' · checkpoint unavailable, use Export JSON'
  }
}

/** Export a single portable run, even after timeout or early stop. */
function save() {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
  )
  a.download = 'whisper-series-7.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 3000)
}

/** Include time spent downloading and compiling across resumptions. */
function elapsed() {
  return spent + performance.now() - start
}

/** Verify and decode each source once. */
async function fixtures(signal) {
  const ctx = new OfflineAudioContext(1, 1, 16000)
  const read = async (path) =>
    (await fetch('../' + path + '.json', { signal })).json()
  const basic = await read('test'),
    paired = await read('paired')
  const six = order('joined').map((i) => basic[i])
  for (const clip of [...six, ...paired.flat()]) {
    const bytes = await (
      await fetch('../' + clip.id + '.wav', { signal })
    ).arrayBuffer()
    if ((await digest(bytes)) !== clip.sha256)
      throw Error('Incorrect fixture ' + clip.id)
    clip.pcm = (await ctx.decodeAudioData(bytes)).getChannelData(0)
    report.sources[clip.id] = clip.sha256
  }
  const clips = joinClips(six)
  report.pcmHash = await digest(clips[0].pcm)
  const ref = await (await fetch('./cpu.json', { signal })).json()
  report.cpu = {
    id: ref.id,
    text: ref.text,
    words: ref.words,
    wordErrors: ref.wordErrors,
    assets: ref.assets,
    pcmMatches: report.pcmHash === ref.sha256,
  }
  const balanced = joinClips(six.map((c) => ({ ...c, pcm: matchLevel(c.pcm) })))
  const extra = paired.map((group) => joinClips(group, [group[0].language])[0])
  return {
    clips,
    balanced,
    extra: extra.slice(0, 8).flatMap((c, i) => [c, extra[i + 8]]),
  }
}

/** Stream missing weights to Cache Storage once instead of downloading per worker. */
async function ensure(name, signal) {
  if (verified.has(name)) return
  if (unavailable.has(name)) throw Error('Unavailable graph ' + name)
  const url =
    'https://huggingface.co/onnx-community/whisper-large-v3-ONNX/resolve/' +
    revision +
    '/onnx/' +
    name +
    '.onnx'
  try {
    const hit = await cache.match(url)
    if (hit) await hit.body?.cancel()
    else {
      render('Caching ' + name)
      const response = await fetch(url, {
        signal: AbortSignal.any([signal, AbortSignal.timeout(600000)]),
      })
      if (response.status !== 200) throw Error('Model HTTP ' + response.status)
      await cache.put(url, response)
    }
    verified.add(name)
  } catch (e) {
    unavailable.add(name)
    throw e
  }
}

/** Bound a single worker call and detach cancellation handlers as soon as it settles. */
function call(message, ms, signal) {
  signal.throwIfAborted()
  return new Promise((resolve, reject) => {
    const stop = () => finish(null, signal.reason)
    const timer = setTimeout(() => finish(null, 'worker timeout'), ms)
    function finish(value, error, recoverable = false) {
      clearTimeout(timer)
      signal.removeEventListener('abort', stop)
      worker.onmessage = worker.onerror = worker.onmessageerror = null
      if (error) reject(Object.assign(Error(error), { recoverable }))
      else resolve(value)
    }
    signal.addEventListener('abort', stop, { once: true })
    worker.onerror = (e) => finish(null, e.message || 'worker failed')
    worker.onmessageerror = () => finish(null, 'worker message failure')
    worker.onmessage = ({ data }) => {
      if (data.done) return finish(data.value, data.error, !!message.clip)
      active.stage = data.progress
      if (data.graphs?.length) active.graphs = data.graphs
      el('status').textContent = active.name + ' · ' + data.progress
    }
    worker.postMessage(message)
  })
}

/** One worker per graph pair. Preserve every completed clip across reloads. */
async function group([name, override, patch], tasks, signal) {
  signal.throwIfAborted()
  const recipe = resolveSettings(series7Overrides(override))
  const g = (report.groups[name] ??= {
    name,
    recipe,
    patch,
    tasks: tasks.map(([key, clip, overrides, probe]) => ({
      key,
      id: clip.id,
      overrides,
      probe,
    })),
    rows: {},
    status: 'pending',
  })
  if (['complete', 'partial', 'failed'].includes(g.status)) return
  if (g.status === 'running' && g.retried) {
    g.status = 'failed'
    g.error = 'Repeated browser interruption. Skipped on resume.'
    return
  }
  g.retried = g.status === 'running'
  active = g
  g.status = 'running'
  delete g.error
  delete g.unattempted
  const t = performance.now()
  try {
    render('Loading ' + name)
    await ensure('encoder_model_' + recipe.encoder, signal)
    if (tasks.length)
      await ensure('decoder_model_merged_' + recipe.decoder, signal)
    worker = new Worker('./sweep-worker.js', { type: 'module' })
    g.load = await call({ recipe, patch }, 180000, signal)
    g.loadMs = performance.now() - t
    for (const [key, clip, overrides, probe] of tasks) {
      signal.throwIfAborted()
      if (g.rows[key]) continue
      g.stage = key
      render(name + ' · ' + key)
      try {
        g.rows[key] = await call(
          { clip, overrides: { language: clip.language, ...overrides }, probe },
          120000,
          signal,
        )
      } catch (e) {
        if (signal.aborted || !e.recoverable) throw e
        g.rows[key] = { error: String(e).slice(0, 400), id: clip.id, overrides }
        continue
      }
      g.rows[key].probe = probe
      g.rows[key].visible = !document.hidden
    }
    g.status = Object.values(g.rows).some((r) => r.error)
      ? 'partial'
      : 'complete'
  } catch (e) {
    g.error = String(e).slice(0, 400)
    g.status = signal.aborted ? 'interrupted' : 'failed'
    if (signal.aborted) throw e
  } finally {
    worker?.terminate()
    worker = null
    render(name + ' · ' + g.status)
  }
}

/** Run fixed controls before tuning. Score on common recordings only. */
async function sweep({ clips, balanced, extra }, signal) {
  const groups = report.groups
  const pair = (key, opts, inputs = clips) =>
    inputs.map((c) => [key + '-' + c.language, c, opts])
  const plain = [
    ['plain-nl', clips[0], {}, 'browser'],
    ['plain-en', clips[1], {}],
  ]
  const probes = [
    ['fixed', clips[0], {}, 'fixedMel'],
    ['injected', clips[0], {}, 'cpuHidden'],
  ]
  await group(
    controls[0],
    [...plain, ...probes, ['warm', clips[0], {}]],
    signal,
  )
  await group(['trace', {}, 'trace'], [], signal)
  if (!groups.trace.load?.layers)
    await group(['sparse', {}, 'sparse'], [], signal)
  const trace = groups.trace.load || groups.sparse?.load
  report.instrumentationMatches =
    trace?.hash && groups.baseline.rows.fixed?.hash
      ? trace.hash === groups.baseline.rows.fixed.hash
      : null
  report.priority = prioritize(trace?.layers)
  const sequence = controls.slice(1)
  const index = sequence.findIndex(([n]) => n === report.priority.first)
  sequence.unshift(...sequence.splice(index, 1))
  for (const spec of sequence) await group(spec, [...plain, probes[0]], signal)
  // Cross the best measured encoder intervention with the smaller decoder.
  const alternative = rank(groups, ['nl', 'en']).find((x) =>
    controls.slice(4).some(([n]) => n === x.name),
  )
  const selected = controls.find(
    ([n]) => n === (alternative?.name ?? report.priority.first),
  )
  const cross = [
    'cross-' + selected[0],
    { ...selected[1], decoder: 'q4f16' },
    selected[2],
  ]
  const candidates = [...controls, cross]
  await group(cross, [...plain, probes[0]], signal)
  if (
    groups.baseline.rows.injected?.wordErrors == null ||
    groups.baseline.rows.injected.wordErrors > report.cpu.wordErrors
  )
    await group(['decoder-control', { decoder: 'q4f16' }], probes, signal)
  report.screen = rank(groups, ['nl', 'en'], ['plain'], candidates)
  if (!report.screen.length) throw Error('No complete Dutch/English pair')
  const finalists = report.screen.slice(0, 2)
  report.planned = [
    ...new Set([
      ...report.planned,
      ...finalists.flatMap(({ name }) => [
        'tune-' + name,
        'validation-' + name,
      ]),
    ]),
  ]
  for (const { name } of finalists) {
    const [, opt, patch] = candidates.find((c) => c[0] === name)
    const tasks = Object.entries(recipes).flatMap(([k, r]) => pair(k, r))
    for (const [k, r] of [
      ['balanced', {}],
      ['balanced-ts', recipes.timestamps],
    ])
      tasks.push(...pair(k, r, balanced))
    await group(['tune-' + name, opt, patch], tasks, signal)
  }
  const tuned = Object.fromEntries(
    finalists.map(({ name }) => [name, groups['tune-' + name]]),
  )
  report.tuning = rank(tuned, ['nl', 'en'], Object.keys(recipes), candidates)
  for (const { name } of finalists) {
    const [, opt, patch] = candidates.find((c) => c[0] === name)
    const best = report.tuning.find((x) => x.name === name)?.key ?? 'plain'
    const tasks = extra.flatMap((c) =>
      Array.from(new Set(['plain', best]), (k) => [
        k + '-' + c.id,
        c,
        recipes[k],
      ]),
    )
    await group(['validation-' + name, opt, patch], tasks, signal)
  }
  report.validation = []
  for (const { name } of finalists) {
    const rows = groups['validation-' + name].rows
    for (const k of new Set([
      'plain',
      report.tuning.find((x) => x.name === name)?.key ?? 'plain',
    ])) {
      for (const language of ['nl', 'en']) {
        const data = extra
          .filter((c) => c.language === language)
          .map((c) => rows[k + '-' + c.id])
          .filter((r) => r && !r.error)
        const sum = (field) => data.reduce((n, r) => n + r[field], 0)
        report.validation.push({
          name,
          k,
          language,
          n: data.length,
          words: sum('words'),
          errors: sum('wordErrors'),
          wer: data.length === 8 ? sum('wordErrors') / sum('words') : null,
          rtf: data.length === 8 ? sum('ms') / 1000 / sum('seconds') : null,
        })
      }
    }
  }
}

/** One click owns the time limit, wake lock, checkpoints and download. */
async function run(resume) {
  if (!resume)
    report = {
      series: 7,
      version,
      revision,
      backend: 'webgpu',
      runtime: 'Transformers.js 4.3.1',
      browser: navigator.userAgent,
      isolated: crossOriginIsolated,
      started: new Date().toISOString(),
      elapsedMs: 0,
      groups: {},
      sources: {},
      planned: ['trace', ...controls.map((c) => c[0])],
      recipes,
    }
  spent = report.elapsedMs
  start = performance.now()
  controller = new AbortController()
  const { signal } = controller
  unavailable = new Set()
  verified = new Set()
  el('start').disabled = true
  el('resume').hidden = true
  el('stop').disabled = false
  report.status = 'running'
  delete report.error
  const timer = setTimeout(() => controller.abort('budget'), limit - spent)
  const clock = setInterval(() => {
    el('steps').value = elapsed() / 1000
    el('elapsed').textContent =
      Math.floor(elapsed() / 1000) +
      ' / 3600 s · ' +
      (document.hidden ? 'background' : 'visible')
  }, 1000)
  let lock
  try {
    render('Checking WebGPU')
    lock = await navigator.wakeLock?.request('screen').catch(() => null)
    const adapter = await navigator.gpu?.requestAdapter({
      powerPreference: 'high-performance',
    })
    if (
      !adapter?.features.has('shader-f16') ||
      adapter.isFallbackAdapter ||
      adapter.info?.isFallbackAdapter ||
      /swiftshader|llvmpipe|lavapipe|software/i.test(adapter.info?.description)
    )
      throw Error('A physical WebGPU adapter with shader-f16 is required')
    report.adapter = {
      vendor: adapter.info?.vendor,
      architecture: adapter.info?.architecture,
      maxBufferSize: adapter.limits.maxBufferSize,
    }
    cache = await caches.open('transformers-cache')
    render('Checking recordings')
    await sweep(await fixtures(signal), signal)
    report.status = Object.values(report.groups).some(
      (g) => g.status !== 'complete',
    )
      ? 'finished with failures'
      : 'completed'
  } catch (e) {
    report.status = signal.aborted ? signal.reason : 'failed'
    report.error = String(e).slice(0, 400)
  } finally {
    clearTimeout(timer)
    clearInterval(clock)
    lock?.release().catch(() => {})
    el('start').disabled = false
    el('stop').disabled = true
    el('resume').hidden = report.status !== 'stopped'
    report.unattempted = report.planned.filter((name) => !report.groups[name])
    for (const g of Object.values(report.groups))
      g.unattempted = g.tasks
        .filter(({ key }) => !g.rows[key])
        .map(({ key }) => key)
    render(
      report.status +
        ' · ' +
        (report.error || 'check downloads or use Export JSON'),
    )
    controller = null
    save()
  }
}
el('start').onclick = () => run(false)
el('resume').onclick = () => run(true)
el('save').onclick = save
el('stop').onclick = () => controller.abort('stopped')
try {
  report = JSON.parse(sessionStorage.getItem(storage))
  if (report?.version === version) {
    el('resume').hidden = !['running', 'stopped'].includes(report.status)
    render('Previous run · ' + report.status)
  }
} catch {
  report = null
}
