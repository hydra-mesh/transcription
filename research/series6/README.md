# Large V3 FP16 · CPU reference for series 6

[Run the comparison](https://hydra-mesh.github.io/transcription/parallel/series6.html) · [Worker](../../bench/trace.js) · [Reference trace](cpu.json)

Series 5 produced the same Dutch transcription error in all eight no-timestamp WebGPU runs (26 edits in 53 words). The matched CPU run had two edits. Series 6 fixes the decoder inputs so that one different choice cannot change every later comparison. The input is the original 20.52 s Dutch window. Segment timestamps and graph optimizations are disabled. The model revision, decoder prefix, audio digest and 92 decoder calls are in cpu.json.

## What to read in the export

- **cpuHidden** bypasses the GPU encoder. The WebGPU decoder gets the actual native CPU encoder output. A large mismatch here warrants a decoder, execution provider or cache investigation. It does not identify a particular faulty operator or device.
- **fixedEncoder** compares the GPU encoder with CPU when both receive the same CPU features. **fixedMel** then replays decoding from this new encoder output.
- **mel** measures browser feature drift relative to CPU. **localEncoder** and **browserMel** repeat the encoder and forced decoder with the browser's own features. Check pcmMatches before attributing differences to preprocessing.
- **free** runs the original greedy pipeline on audio with no forced continuation. This final warm run reports actual text and edit counts. Replay steps are diagnostics, not quality or throughput measurements.

Each replay starts with empty attention state and builds its own cache with the CPU's token history. The first call feeds four prefix IDs, later calls feed one token. The first step compares all 51,866 raw logits. Every step logs the top five raw scores on each side, GPU scores for the leading CPU candidates and invalid values. A raw winner can change without changing the emitted token due to masking or a near tie. Inspect score margins and the first changed winner together. For the first token CPU scored 13.6875 for “ Vol” and 10.0390625 for “ V”. The diagnostic checks GPU submissions, but some operators can execute on CPU.

## Provenance and checks

Derived from [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/nl_nl), Conneau et al. (2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The first three Dutch recordings selected in [fixtures.py](../../fixtures.py) were decoded to mono float32 at 16 kHz, joined without gain adjustment and transformed with Transformers.js 4.3.1. The Linux CPU run used ONNX Runtime Node 1.30.0 and the pinned [FP16 export](../../docs/precision-assets.json). The binary files are derived tensors, little-endian float32. Shapes are 1×128×3000 (mel), 1×1500×1280 (hidden) and 51866 (last prefix position logits). The worker verifies SHA-256 before use. The packer reads a previously captured native trace and tensors. It never fetches weights.

From the repo root, after building and serving site on localhost, run:

```sh
python research/series6/test_browser.py http://localhost:8000/parallel/series6.html /path/to/whisper-large-v3-ONNX
```

The test uses Python Playwright, Chromium and the pinned local configuration and tokenizer JSON files. It injects simulated ONNX sessions into the real Transformers.js bundle, deliberately changes the winner on the third call of one replay and verifies the forced inputs, report, download and recovery. No hardware result is inferred from this test.
