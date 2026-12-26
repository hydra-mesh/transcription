# Streaming speech in, confirmed text out

Phase 1 design. [Types](contract.ts) describe the proposed interface to an already configured recognizer. There is no runtime export or batch API. The browser host supplies a stream of short mono frames. The consumer receives confirmed text as the session progresses, without waiting for the end of the meeting.

```ts
// Example consumer inside an async function. The application owns the sink.
for await (const event of recognizer.transcribe(frames, { resume, signal, context })) {
  if (event.kind === 'interrupted') {
    await reportInterruption(event)
    break
  }
  await saveSegmentsAndCursorTogether(event.from, event.segments, event.to)
}
```

A fresh session starts at a caller-defined epoch with nextSample and nextSequence both zero. There is one active run per recognizer. The host can wrap a browser ReadableStream in an async generator or supply a bounded queue fed by its audio callback. A file replay uses the same frame stream.

## Input and time

- Use finite mono Float32 samples in [−1, 1] or signed PCM16 divided by 32,768. Reject other rates, empty frames and invalid indices at runtime. Start samples are nonnegative safe integers. Copy mutable PCM into bounded storage before asking for the next frame.
- For [audio-fusion speech output](https://github.com/hydra-mesh/audio-fusion/tree/6daa4dc4feeca9144a597feb6b330b07e4ca9e2f#audio-for-transcription), select mixed output. Use block.time in milliseconds, already adjusted for processing latency. Set startSample to Math.round((block.time − epochStartMs) × 16) with a shared fixed origin. Do not subtract latency again or use packet arrival times. Each block contains 320 samples at 16 kHz. Pull every 20 ms, even through silence. Drain the final block with one extra pull before closing input.
- Require the next frame to start exactly at the previous end. Two separated channels at the same timestamp are concurrent. Never concatenate them. Keep microphone focus metadata outside this mono contract. A focus ID cannot identify a speaker.
- Let a pausable producer wait for demand. A live producer needs an explicit queue limit and retention strategy. Signal overrun immediately and stop the run if capture outpaces storage. Report received and confirmed positions, buffer occupancy and RTF even while no words are produced. Bound the output queue too.

## Internal windows and confirmation

For a minute of input, schedule several windows within Whisper's normal 30 s limit. The PCM frame size, inference stride and confirmation delay are different quantities. Keep only the rolling audio and the previous uncommitted hypothesis. Never pass the whole session to a single decode.

Compare a simple fixed-window baseline against a [LocalAgreement](https://github.com/ufal/whisper_streaming) experiment. With overlap, compare two successive decodes that include new speech or silence. Establish agreement only on the uncommitted prefix at compatible absolute times. If only segment timestamps are available, confirm through the last complete matching segment. Preserve the original emitted text and do not infer word positions by evenly dividing a segment. Identical words at distinct times may be intentional repetitions. Do not deduplicate globally by string. [AlignAtt](https://github.com/ufal/SimulStreaming) requires attention data whose availability must be checked on the actual export.

Never trim unconfirmed speech. If agreement stalls at capacity, return an explicit interruption. On a normal end, decode the remaining tail once, flag an interruption if the boundary cannot be established, and drain before ending the iterator. Abort, early consumer return and dispose cancel work without flushing. Discard stale asynchronous results after cancellation or reset. Dispose releases model resources. A new run starts with clean decoder state.

## Commits, recovery and context

Treat each commit as one transaction covering [from.nextSample, to.nextSample) in a single epoch. Advance the sequence once and the sample cursor strictly forward. Segments are ordered within that interval. Confirmed silence can advance the cursor without text. A speech detector alone is insufficient to confirm silence. A gap, overlap or changed epoch ends the current run explicitly. Model failures reject the iterator.

The application atomically compares the stored cursor with from and stores the segments plus to. Fence stale writers during reassignment. The application retains unconfirmed PCM until its own acknowledgement. For example, after accepting 48,000 samples but durably confirming 32,000, resume the same epoch and sequence at 32,000, replay the 16,000 retained samples and then supply new frames. Never resume from the received position. If history is missing, record the unrecoverable range before starting a new epoch. Recovery guarantees depend on the caller's storage and idempotence.

Use [approved context](../contract.ts) only. Snapshot replacements at the next decode, clear previous prompt history and invalidate pending prefix comparisons across a change. An empty snapshot clears hints. A privacy reset cancels the entire run and changes the epoch. No raw text or audio goes into stats.

## Verification

Run the [compile-time checks](contract.test.ts) from the repository root.

```sh
npx --yes --package typescript@5.9.3 tsc -p research/streaming
```

These check shape only. Before choosing a confirmation policy, measure boundary errors, intentional repetitions, quiet turns, effective RTF including redecoding, p95 commit lag and queue growth. Exercise context replacement, end-of-stream tails, cancellation, stale workers and crash recovery between delivery and acknowledgement. Check long-session sample accuracy with accelerated replay and separately verify sustained physical performance.
