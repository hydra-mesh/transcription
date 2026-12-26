# Hydra transcription

Turn live speech into text on the device that receives the audio. The planned TypeScript library accepts a stream of timestamped mono audio and emits confirmed text as people speak. It has one [streaming interface](research/streaming/README.md). Audio files for testing use the same flow of frames.

**Current status.** Browser experiments and research contracts are available. The production library has not shipped. We have selected **Transformers.js** for Whisper. It handles preprocessing, tokenizer and decoding, and uses ONNX Runtime Web to execute the model. The same application can select WebGPU or CPU via WASM per device. The owner still needs to select the production model and precision profiles.

## Try it in your browser

- [Series 7 · one-click WebGPU investigation](https://hydra-mesh.github.io/transcription/parallel/series7.html) compares Large V3 graph settings and tests finalists on separate Dutch and English audio. [Typed defaults and overrides](config/README.md) · [Test design](research/series7/README.md)

- [Series 6 · Dutch numerical comparison](https://hydra-mesh.github.io/transcription/parallel/series6.html) compares WebGPU and CPU at each decoder step.

- [Series 5 · Dutch accuracy](https://hydra-mesh.github.io/transcription/parallel/series5.html) compares repeated transcripts, language order, timestamps and graph optimizations in one JSON download.

- [Series 4 · Large V3 FP16](https://hydra-mesh.github.io/transcription/parallel/fp16.html) tests loading and recognition on WebGPU. Read the [download and memory notes](bench/README.md) first.
- [Compare configurations](https://hydra-mesh.github.io/transcription/) on Dutch and English recordings.
- [Review the options](research/README.md) and [earlier measurements](docs/BENCHMARK-REPORT.md).
- [Implementation brief](docs/IMPLEMENTATION-NOTES.md) and [Hydra Mesh](https://github.com/hydra-mesh).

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
