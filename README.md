# transcription

Browser-first, resource-aware Whisper transcription with CPU and WebGPU acceleration and continuous audio streaming.

Part of the [Hydra Mesh](https://github.com/hydra-mesh) ecosystem; usable as a standalone JavaScript/TypeScript library.

## Goal

Turn timestamped mono PCM into accurate, committed transcript segments locally, without installing native software or sending speech to an external service. Qualify multilingual Whisper **large-v3** and **large-v3-turbo** with CPU/WASM and WebGPU, configurable precision, CPU threads, best-effort memory budgets, model lifecycle and cached artifacts. Provide useful workload measurements and explicit errors to an external scheduler. Audio and transcripts remain volatile; only model/runtime artifacts may be cached.

## Status

**Phase 1 • [Benchmark report](docs/BENCHMARK-REPORT.md).** Browser experiments and native quality controls only. Hardware qualification is incomplete and the runtime and profiles await the owner’s decision.

- [Implementation assignment and candidate libraries](docs/IMPLEMENTATION-NOTES.md)
- Experimental benchmark: https://hydra-mesh.github.io/transcription/
- Related modules: [audio-fusion](https://github.com/hydra-mesh/audio-fusion), [device-profiler](https://github.com/hydra-mesh/device-profiler), [peer-network](https://github.com/hydra-mesh/peer-network).

Start with [phase 1 of the implementation assignment](docs/IMPLEMENTATION-NOTES.md#execution-order-and-owner-decision). Benchmark the candidates using the [Dutch and English test material](docs/IMPLEMENTATION-NOTES.md#6-reproducible-benchmarks-and-datasets), publish the benchmark page and present the results and recommendation to the owner. Stop and wait for the owner’s explicit choice of runtime and profiles. Phase 2 delivers the selected library, automated tests and verified GitHub installation and API examples.

## Phase 1 • choosing for quality

[Verified context, joint defaults and storage ownership](docs/INTEGRATION.md)

[Run the compute lab](https://hydra-mesh.github.io/transcription/parallel/probe.html) · [Profiling experiments](docs/PROFILING.md) · [Paired quality index](docs/quality/INDEX.md) · [Quality protocol](docs/quality/README.md) · [Proposed TypeScript contract](research/contract.ts)

Rank configurations by recognition quality on matched, relevant speech. Let the scheduler set acceptable lag, uncertainty and real-time margin for the current workload. Compare speed within a quality tier after checking eligibility. Synthetic layers provide hints about relative compute costs. A device still needs to load the real model and demonstrate sustained throughput before qualification.

### Interpreting RTF

Divide busy processing time by the duration of **new** audio processed. Include work on overlaps, retries and confirmation in the numerator. The table assumes steady throughput, continuous input, no initial backlog and no dropped audio.

| RTF | Processing for 60 min of audio | Total spare time per hour | Time to catch up after a 1 min stall |
|---:|---:|---:|---:|
| 0.50 | 30 min | 30 min | 1 min |
| 0.70 | 42 min | 18 min | 2 min 20 s |
| 0.80 | 48 min | 12 min | 4 min |
| 0.90 | 54 min | 6 min | 9 min |
| 0.95 | 57 min | 3 min | 19 min |
| 1.00 | 60 min | none | never at this rate |

At RTF 0.90 the six minutes are a theoretical **processing reserve**. Recording and buffering must continue throughout a stall. A one-minute pause creates a full minute of queued audio. Catch-up after resuming takes **pause × RTF / (1 − RTF)** while new speech arrives. A late stall can leave work outstanding at the end of the hour. Above 1, the queue grows. At 1.20 about 10 minutes of incoming audio remain unprocessed after an hour of continuous work. Lost microphone samples cannot be recovered from spare time.

A scheduler might accept 0.90 under stable conditions with enough buffering, or select a different peer if thermal throttling or a competing LLM is likely. Inspect recent RTF, sustained queue growth and end-to-end delay together. The library should keep reporting them and leave placement, thresholds and failover to Hydra.
