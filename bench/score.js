function distance(a, b) {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i)
  for (const x of a) {
    const next = [row[0] + 1]
    for (let i = 0; i < b.length; i++)
      next.push(
        Math.min(row[i + 1] + 1, next[i] + 1, row[i] + Number(x !== b[i])),
      )
    row = next
  }
  return row.at(-1)
}
export function score(reference, text) {
  const [a, b] = [reference, text].map(
    (t) =>
      t
        .normalize('NFC')
        .toLowerCase()
        .match(/[\p{L}\p{M}\p{N}]+/gu) || [],
  )
  const chars = a.join('')
  return {
    words: a.length,
    wordErrors: distance(a, b),
    chars: chars.length,
    charErrors: distance(chars, b.join('')),
  }
}
