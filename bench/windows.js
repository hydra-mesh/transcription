// Same six utterances for split and joined runs, in the same order within each language.
export const order = (mode) => {
  if (mode === 'short') return [0, 4]
  if (mode === 'split' || mode === 'joined') return [0, 1, 2, 4, 5, 7]
  return [0, 4, 1, 5, 2, 6, 3, 7]
}
export function joinClips(clips, languages = ['nl', 'en']) {
  return languages.map((language) => {
    const group = clips.filter((c) => c.language === language)
    const length = group.reduce((n, c) => n + c.pcm.length, 0)
    if (!length || length > 30 * 16000)
      throw Error('Invalid Whisper window length')
    const pcm = new Float32Array(length)
    let offset = 0
    for (const c of group) {
      pcm.set(c.pcm, offset)
      offset += c.pcm.length
    }
    return {
      language,
      id: group.map((c) => c.id).join('+'),
      reference: group.map((c) => c.reference).join(' '),
      pcm,
    }
  })
}

// Post-hoc diagnostic using known boundaries. Never used on the live microphone.
export function matchLevel(pcm) {
  let sum = 0
  for (const x of pcm) sum += x * x
  if (!sum) return pcm
  const rms = Math.sqrt(sum / pcm.length)
  return pcm.map((x) => (x * 0.02) / rms)
}
