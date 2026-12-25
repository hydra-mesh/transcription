# transcription

Browser-first, resource-aware Whisper transcription with CPU and WebGPU acceleration and continuous audio streaming.

Part of the [Hydra Mesh](https://github.com/hydra-mesh) ecosystem; usable as a standalone JavaScript/TypeScript library.

## Goal

Turn timestamped mono PCM into accurate, committed transcript segments locally, without installing native software or sending speech to an external service. Qualify multilingual Whisper **large-v3** and **large-v3-turbo** with CPU/WASM and WebGPU, configurable precision, CPU threads, best-effort memory budgets, model lifecycle and cached artifacts. Provide useful workload measurements and explicit errors to an external scheduler. Audio and transcripts remain volatile; only model/runtime artifacts may be cached.

## Status

**Research and implementation planned.** No finished API, model qualification or deployment is claimed yet.

- [Implementation assignment and candidate libraries](docs/IMPLEMENTATION-NOTES.md)
- Planned public benchmark and live transcription demo: https://hydra-mesh.github.io/transcription/
- Related modules: [audio-fusion](https://github.com/hydra-mesh/audio-fusion), [device-profiler](https://github.com/hydra-mesh/device-profiler), [peer-network](https://github.com/hydra-mesh/peer-network).

The coding agent should compare existing implementations, select one tested CPU/GPU-capable browser runtime, deliver the working library and automated tests, deploy the benchmark page, and replace this README with verified installation and API examples. Distribution is through GitHub rather than requiring an npm registry release.
