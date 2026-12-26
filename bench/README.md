# Browser experiments

## Series 7 · automated investigation

[Start series 7](https://hydra-mesh.github.io/transcription/parallel/series7.html) for the automated follow-up to series 6. See [measurements, controls and limits](../research/series7/README.md).

## Series 6 · compare intermediate values

[Run series 6](https://hydra-mesh.github.io/transcription/parallel/series6.html) on the same laptop. A single worker compares Dutch features, encoder states and three forced decoder traces, then transcribes freely. See [the reference and interpretation](../research/series6/README.md).

## Series 5 · reproduce the Dutch error

[Start series 5](https://hydra-mesh.github.io/transcription/parallel/series5.html) in the same Edge profile as series 4. Keep this tab visible. The previous run reported 31 edits on 53 Dutch words and 4 on 55 English words. These numbers alone cannot tell us whether words were omitted, substituted or repeated.

The [plan](series5.js) starts six fresh workers sequentially with the same full FP16 model and decoder-first loader. Each sequence runs twice in its worker.

| Sessions | First pair | Segment timestamps | ORT optimizations |
|---|---|---|---|
| 1 and 2 | NL then EN, EN then NL | On | Disabled |
| 3 and 4 | NL then EN, EN then NL | Off | Disabled |
| 5 and 6 | NL then EN | On | Basic, then all |

Compare session 1 with 2 for order, 1 with 3 and 2 with 4 for timestamps, and 1 with 5 and 6 for graph optimizations. Compare repeated passes within each session. Fresh workers reset model state. Browser caches, temperature and background load can still change across the series. These are repeated observations of the same audio.

The automatic JSON download includes raw public test transcripts, references, available timestamp segments, WER, timing, WebGPU submissions and failed attempts. Empty output counts as omissions. The page uses a separate sessionStorage checkpoint and no microphone. Export manually if the automatic download is blocked. After a reload, export before restarting. Each session can read 3.09 GB from cache or fetch it again. Without cached weights, allow up to 18.6 GB for the series.

Run `python research/test_series5.py http://localhost:8000/parallel/series5.html` after the local build described below. It uses actual WAVs and worker logic with simulated model sessions to check the matrix, transcripts, error recovery, cancellation and single-file download.

## Series 4 · loading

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
