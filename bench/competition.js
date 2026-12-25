// Run a bounded, local language model during a paced replay. Never export text.
export async function compete(url, signal, report, run) {
  const llm = new Worker(url, { type: 'module' })
  const start = performance.now()
  let timer, cancel
  try {
    let ready
    const warmed = new Promise((resolve) => {
      ready = resolve
    })
    const failed = new Promise((_, reject) => {
      const fail = () => reject(Error('Concurrent LLM stopped or unavailable'))
      timer = setTimeout(fail, 600000)
      cancel = () => reject(Error('Cancelled'))
      signal.addEventListener('abort', cancel, { once: true })
      llm.onerror = llm.onmessageerror = fail
      llm.onmessage = ({ data }) => {
        if (!data.cycles) return fail()
        report.llmCycles = data.cycles
        ready()
      }
    })
    await Promise.race([warmed, failed])
    report.llmWarmupMs = performance.now() - start
    await Promise.race([run(), failed])
    if (report.llmCycles < 2) throw Error('Concurrent LLM made no progress')
  } finally {
    signal.removeEventListener('abort', cancel)
    clearTimeout(timer)
    llm.terminate()
  }
}
