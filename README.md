# transcription

Browser-first, resource-aware Whisper transcription with CPU and WebGPU acceleration and continuous audio streaming.

Part of the [Hydra Mesh](https://github.com/hydra-mesh) ecosystem; usable as a standalone JavaScript/TypeScript library.

## Goal

Turn timestamped mono PCM into accurate, committed transcript segments locally, without installing native software or sending speech to an external service. Qualify multilingual Whisper **large-v3** and **large-v3-turbo** with CPU/WASM and WebGPU, configurable precision, CPU threads, best-effort memory budgets, model lifecycle and cached artifacts. Provide useful workload measurements and explicit errors to an external scheduler. Audio and transcripts remain volatile; only model/runtime artifacts may be cached.

## Status

**Phase 1 • [Benchmark report](docs/BENCHMARK-REPORT.md).** Browser experiments only. Hardware qualification is incomplete and the runtime and profiles await the owner’s decision.

- [Implementation assignment and candidate libraries](docs/IMPLEMENTATION-NOTES.md)
- Experimental benchmark: https://hydra-mesh.github.io/transcription/
- Related modules: [audio-fusion](https://github.com/hydra-mesh/audio-fusion), [device-profiler](https://github.com/hydra-mesh/device-profiler), [peer-network](https://github.com/hydra-mesh/peer-network).

Start with [phase 1 of the implementation assignment](docs/IMPLEMENTATION-NOTES.md#execution-order-and-owner-decision). Benchmark the candidates using the [Dutch and English test material](docs/IMPLEMENTATION-NOTES.md#6-reproducible-benchmarks-and-datasets), publish the benchmark page and present the results and recommendation to the owner. Stop and wait for the owner’s explicit choice of runtime and profiles. Phase 2 delivers the selected library, automated tests and verified GitHub installation and API examples.
