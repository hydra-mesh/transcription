/** Hash only compact inputs, never a gigabyte model. */
export async function digest(bytes) {
  return Array.from(
    new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
    (x) => x.toString(16).padStart(2, '0'),
  ).join('')
}

/** Prepare an in-place, prefix-only ONNX edit. Initializers stay byte-for-byte identical. */
export function editFor({ end, edits, prefixHash }, key) {
  const prefix = Uint8Array.from(atob(edits[key]), (c) => c.charCodeAt(0))
  const delta = 19 + prefix.length - end
  if (delta < 0) throw Error('Unexpected patch length')
  return {
    delta,
    /** Shift the original suffix once inside the oversized allocation. */
    async apply(bytes) {
      if ((await digest(bytes.subarray(0, end))) !== prefixHash)
        throw Error('Unexpected encoder graph')
      bytes.copyWithin(end + delta, end, bytes.length - delta)
      bytes.set(prefix, 19)
    },
  }
}
