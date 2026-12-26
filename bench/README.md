# Browser experiments

[Series 4](https://hydra-mesh.github.io/transcription/parallel/fp16.html) checks whether full Large V3 FP16 can load and transcribe both languages on WebGPU. Close other memory-heavy tabs, keep the page visible and select **Start series 4**. Export one JSON file when the page stops, even after a failure. No microphone or transcript is exported. A cold attempt fetches up to 3.09 GB of model weights. All retries together can transfer about 8 GB. The worker reads existing cache entries. It avoids writing a second copy of newly fetched graphs.

## What happens during series 4?

1. [The controller](fp16.js) checks the six public FLEURS WAV files against their SHA-256 digests and forms the same Dutch and English windows as series 3. The worker requires a non-fallback WebGPU adapter with shader-f16.
2. [The worker](fp16-worker.js) loads the decoder and then the encoder, keeping the first session live. It preallocates each graph's byte buffer and disables ORT graph optimizations. The previous [isolated WASM comparison](../docs/PROFILING.md#full-fp16-decoder-isolation) motivated this experiment. Byte counts guard against incomplete transfers. The worker does not independently hash the model.
3. On load failure, a fresh worker tries encoder first. If both loads fail, [the isolated test](diagnose.js) tries just the decoder. A decoder-only success says nothing about combined inference. No alternative precision or model is substituted.
4. After the first complete load, the same Transformers.js pipeline handles NL and EN with segment timestamps and greedy decoding. Each clip needs nonempty output and WebGPU queue submissions. Some operators may still run on CPU. The JSON separates load time, inference RTF and word errors. A failed inference is distinct from a failed load.
5. Stop terminates the worker. Each worker request has a 15 minute limit. The current report replaces a single sessionStorage checkpoint. After interruption, try reloading the same tab and export before restarting. Browser storage restrictions or a lost tab can prevent recovery.

The [build](../build.sh) exposes one private session factory in a separate copy of the pinned Transformers.js bundle. This is a version-specific experiment to control download and compilation order. Verify the hook on upgrades. Ordinary runs still use [worker.js](worker.js).

## Check locally

Run `npm ci --ignore-scripts`, `npm test` and `npm run build` from the root. Serve `site` over localhost. With Python Playwright and Chromium installed, run `python research/test_series4.py http://localhost:8000/parallel/fp16.html` against your server. It checks unsupported hardware, success, retries, missing dispatch, interruption, cancellation and JSON export using real audio and simulated responses. It cannot certify hardware speed or model quality.
