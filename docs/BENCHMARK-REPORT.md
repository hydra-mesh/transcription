# Phase 1 • Browser Whisper feasibility

[Run the benchmark](https://hydra-mesh.github.io/transcription/) · [Machine-readable results](results.json) · [Verified model manifest](models.json)

## Follow-up on the owner’s laptop

[Paired quality index](quality/INDEX.md) · [Quality and profiling](PROFILING.md) · [Windows observations by configuration](lab/browser-index.json) · [Synthetic benchmark](https://hydra-mesh.github.io/transcription/parallel/probe.html)

On Windows, Edge 159, Core i7-1360P with integrated graphics, the following direct adapter runs used the same six FLEURS utterances (53 NL words, 55 EN). All are short idle trials. Threads are requested WASM limits, including for CPU work on a GPU path. Ranges cover repeats. WER counts the same recordings only once per condition.

| Window policy | Model and precision | Path | NL WER | EN WER | RTF |
|---|---|---|---:|---:|---:|
| Joined | Turbo Q8 | WASM 4 | 3.77% | 7.27% | 0.644–0.945 |
| Joined | Turbo Q8 | WASM 8 | 3.77% | 7.27% | 0.674 |
| Joined | Turbo Q8 | WebGPU 4 | 3.77% | 7.27% | 1.269 |
| Joined | Large V3 Q8 | WASM 4 | 3.77% | 9.09% | 1.150 |
| Joined | Turbo FP16 | WebGPU 4 | 3.77% | 9.09% | 0.375–0.433 |
| Joined | Turbo Q4F16 | WebGPU 4 | 3.77% | 10.91% | 0.283–0.404 |
| Joined | Large V3 Q4F16 | WebGPU 4 | 5.66% | 10.91% | 0.516 |
| Joined | Large V3 FP16 → Q4F16 | WebGPU 4 | 5.66% | 9.09% | 0.883 |
| Paced individual | Large V3 FP16 → Q4F16 | WebGPU 4 | 3.77% | 7.27% | 1.436 |
| Paced individual | Large V3 Q4F16 | WebGPU 4 | 5.66% | 9.09% | 1.264 |
| Paced individual | Turbo FP16 | WebGPU 4 | 3.77% | 9.09% | 0.882 |
| Paced individual | Turbo Q4F16 | WebGPU 4 | 3.77% | 9.09% | 0.665 |

A single edit changes one language score by about 1.8 percentage points. Neither a universal quality ordering nor a causal hardware explanation follows. Recheck Turbo Q8 on CPU and Turbo FP16 on GPU for long windows. For short windows recheck Turbo Q4F16 alongside FP16. Test sustained performance while the LLM runs, on actual meeting audio. Full FP16 decoder loads failed on this GPU path. WebNN and full FP32 have no inference scores. No production choice has been made.

## Original Linux feasibility run

**Decision pending. No profile qualified.** On this Linux VM, direct Transformers.js / ONNX Runtime Web with Turbo Q8 was fastest across the two public clips. Even this configuration needed 121.24 seconds to process 17.04 seconds of audio at idle with four threads. No physical GPU was available. Do not assign this device a live session based on these results.

**Recommendation for the next hardware screen.** Use the direct runtime first, Turbo Q8 as the first CPU candidate, full Q8 as a quality reference. Keep one thread for ordinary Pages and try four where isolated. Compare the same profiles on physical WebGPU, then check alternative precision only on devices with headroom. There is no measured GPU winner. The explicit WASM provider avoids ASR WebGPU dispatch and can leave the GPU for the LLM, but CPU, memory bandwidth, power and thermal contention remain. Require actual output on both paths, acceptable meeting quality, bounded lag and sustained loaded RTF below 1 (preferably ≤0.7) before recommending deployment. Wait for the owner's explicit runtime and configuration selection before phase 2.

## Measurements by device

Only one device was available. Debian Linux x86-64 cloud VM, Intel Xeon Platinum 8370C at 2.80 GHz, CPU quota 400000/100000, 16 GiB cgroup memory, Chromium 156.0.8078.79 headless. No DRI device or NVIDIA device. Chromium exposed navigator.gpu but requestAdapter returned null. No security or GPU feature flags. Inference ran in browser workers. No ASR server.

**Linux • CPU/WASM.** Direct = Transformers.js, Wrapper = browser-whisper (WASM confirmed by console), cpp = whisper.cpp. Threads are requested limits, not measured thread occupancy. One thread means non-isolated, four means locally served with COOP/COEP. Wrapper used automatic settings in the isolated context. Times in seconds. RTF below one is faster than the audio. Load is time to ready or failure, separately from inference. RSS is sampled browser-process footprint in GiB.

| Configuration | Threads | Load condition | Startup s | RSS GiB | NL s / RTF | EN s / RTF | Combined RTF |
|---|---:|---|---:|---:|---:|---:|---:|
| Direct Full Q8 | 1 | idle | 49.55 | 6.72 | 125.84 / 19.42 | 113.44 / 10.74 | 14.04 |
| Direct Turbo Q8 | 1 | idle | 31.72 | 4.06 | 86.45 / 13.34 | 89.46 / 8.47 | 10.32 |
| Direct Full Q8 | 4 | idle | 39.26 | 6.75 | 97.76 / 15.09 | 81.82 / 7.75 | 10.54 |
| Direct Turbo Q8 | 4 | idle | 31.61 | 4.09 | 62.83 / 9.70 | 58.41 / 5.53 | 7.12 |
| Direct Full Q8 | 4 | SmolLM2 | 55.59 | 6.84 | 113.56 / 17.52 | 112.10 / 10.62 | 13.24 |
| Direct Turbo Q8 | 4 | SmolLM2 | 24.90 | 4.65 | 73.80 / 11.39 | 64.26 / 6.09 | 8.10 |
| Wrapper Turbo Q8 | auto | idle | 102.53 | 5.26 | 64.85 / 10.01 | 66.12 / 6.26 | 7.69 |
| cpp Turbo Q5_0 | 1 | idle | 22.96 | 3.15 | — | — | TIMEOUT |
| cpp Turbo Q5_0 | 4 | idle | 16.30 | 3.13 | 242.76 / 37.46 | 264.54 / 25.05 | 29.77 |
| cpp Full Q5_0 | 4 | idle | 28.07 | 5.01 | — | — | FAIL_INIT |
| cpp Full Q5_0 | 1 | idle | 22.37 | 4.98 | — | — | FAIL_INIT |

**Effect of load.** SmolLM2-135M-Instruct, Apache 2.0, Q8 WASM on one extra thread, greedy generation up to 32 new tokens per identical public prompt. Started after ASR startup, with one completed warmup generation before ASR input. 14 cycles including warmup alongside Turbo, 46 alongside full. See [load worker](../research/load.js). This is a bounded CPU contention probe, not Hydra's deployment or GPU load. Turbo combined RTF rose by 14% and full by 26% versus four-thread idle. Single runs cannot isolate normal variability. First-call and load times are not steady-state estimates.

**Accuracy on the two FLEURS utterances.** All completed configurations and load conditions had the same word error counts. Full had one fewer character edit on the Dutch item. The normalized errors need not involve the same words. This sample is too small to rank general accuracy.

| Model | NL WER | NL CER | EN WER | EN CER |
|---|---:|---:|---:|---:|
| Full Q8 | 2/15 (13.3%) | 1/87 (1.1%) | 2/19 (10.5%) | 3/81 (3.7%) |
| Turbo Q8 and Q5_0 | 2/15 (13.3%) | 2/87 (2.3%) | 2/19 (10.5%) | 3/81 (3.7%) |

**Synthetic dialogue • isolated, idle.** This is an extra probe and is not included in the FLEURS figures.

| Configuration | WER | CER | Exact names | English phrase exact | RTF |
|---|---:|---:|---:|---|---:|
| Direct Full Q8 | 5/28 (17.9%) | 3/110 (2.7%) | 1/2 | False | 8.48 |
| Direct Turbo Q8 | 3/28 (10.7%) | 3/110 (2.7%) | 1/2 | True | 5.45 |
| Wrapper Turbo Q8 | 3/28 (10.7%) | 3/110 (2.7%) | 1/2 | True | 5.38 |

## Failures and missing measurements

* **Linux WebGPU BLOCKED** for both models, both direct and cpp. [Pages deployment](https://github.com/hydra-mesh/transcription/actions/runs/51841504514) was verified over HTTPS, HTTP 200, no isolation. On open only HTML and two scripts loaded. The public feasibility path read both test clips, started the worker and rejected all four GPU selections before downloading weights. JSON export and early cancellation passed. The cpp WASM module loaded on the live site. This smoke test did not fetch multi-GB weights over public CORS or verify full on-site inference. ASR measurements used a local static mirror, including non-isolated tests. The browser code measured was abf56ff with local asset paths. a634f88 added cache reporting, formatting and GPU checks. Its deployed worker hash matched the source.
* **In the original run only, Windows, macOS, owner laptops and other Linux machines were untested** across all combinations. Chrome, Edge, Firefox, Safari, mobile, forced CPU on a GPU-equipped machine and software GPU inference were not measured. Wrapper full is unavailable in the stock catalogue. Wrapper GPU cannot be forced through the tested API. Only direct profiles received LLM load. No physical GPU, GPU allocation or per-operator placement evidence.
* **No sustained test admitted.** All completed clip screens exceeded RTF 1, including the longer 12 s dialogue. A short padded Whisper window penalizes short inputs. These data do not establish throughput for other window sizes. No measured streaming p50/p95, backlog trace, boundary omissions, duplication, silence hallucination rate or dropped-sample counts. No four-hour simulation, device loss, offline repeat, cache corruption, handoff or restart qualification. The page offers a paced experimental replay for stronger hardware. Live microphone, consumer API, production tests and installation are outside this phase.
* **cpp full FAIL** at both settings with “Failed to initialize whisper context”. The host recorded no cgroup OOM kill. The exact root cause is unknown. One-thread cpp Turbo was stopped at about 150 s total with no first transcript after over 120 s inference. Four-thread cpp Turbo completed NL and EN, then hit the 620 s process cap during the synthetic probe. The one-thread direct full run completed NL and EN before the 340 s cap cut off an extra dialogue attempt. Discarded incomplete utterances have no score.
* **Cache PARTIAL.** Direct Chromium Cache API writes reported internal errors or quota failures. Wrapper OPFS reported a quota failure. In a separate single-thread cpp Turbo trial startup took 8.67 s and 12.50 s after terminating the worker and waiting two seconds. Both were cache misses with separate GETs. A repetition using the checked-in replay script took 11.28 s and 8.05 s, again both misses. No validated warm-cache time. Browser disk quota and cache state can vary across contexts. Peak RSS includes setup and any partial calls.

## Inputs and scoring

* [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Test split, one fixed utterance per language in the feasibility screen. Dutch nl_nl 10042455874761876908.wav (6.48 s, 15 words), English en_us 1003119935936341070.wav (10.56 s, 19 words). No tuning. Three further IDs per language in [fixtures.py](../fixtures.py) are reserved for the longer page modes. The build extracts eight WAVs and the corresponding public TSV column 4. No private recordings or user transcripts are required.
* Additional 12 s synthetic Belgian Dutch role-play probe, two generated voices, second turn at 40% amplitude, English switch, two invented names. First six seconds per take, concatenated at 16 kHz, mono. Sound-generated test material, SHA-256 c534a9a5f89c08be65ed60eb69af8493e1a686f2acece6970d138b5bd6716ad5. The separate owner fixture includes the script. It measures agreement with intended spelling, including homophones. Accent authenticity was not independently assessed. No overlap, real conversation, background noise or spontaneous Flemish evidence.
* Mono 16 kHz Float32 via OfflineAudioContext. Independent clips, explicit nl/en, transcription, greedy decoding without prompt. Direct ORT uses segment timestamps, wrapper uses its segment path with internal chunking, ggml uses its own defaults with beam and best-of 1, temperature and increment 0. No native model results substituted. Quantization and decoding differ across engines. Each result is one observation. Repeated inputs across thread settings are not new independent samples.
* [Scoring](../bench/score.js) uses NFC, lowercase and contiguous Unicode letters, marks or digits. Punctuation splits tokens. No number expansion or accent folding. WER and CER divide Levenshtein edits by reference words or characters without spaces. Name hits count presence of each target in lowercased ASCII letter tokens. The English switch uses literal case-insensitive substring matching.
* RTF is worker inference time divided by audio duration. Combined RTF divides total time by 17.04 s, excluding the synthetic probe. Calls include feature extraction and decoding. First use may include compilation. Startup measures worker-side imports, loading from a local HTTP mirror and initialization, excluding the internet transfer and worker creation. The wrapper also runs a 1,600-sample silent warmup. Fresh headless context per profile. No guaranteed cold OS file cache. Chromium RSS is the maximum sum across browser processes sampled every 500 ms. This includes shared pages counted more than once, browser overhead and copies. It is not model allocation, VRAM or a minimum RAM requirement.
* [Model manifest](models.json) lists paths under https://huggingface.co/, exact revisions, byte sizes and SHA-256 for the measured profiles. ONNX quantized encoder + merged decoder total 1,821,926,179 B full and 1,084,758,911 B Turbo. GGML Q5_0 sizes are 1,081,140,203 and 574,041,195 B. The local mirror used verified weights. The live page fetches upstream assets without independently hashing multi-GB weights. No model redistribution. The ONNX cards point to OpenAI's [full](https://huggingface.co/openai/whisper-large-v3) and [Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) checkpoints (cards indicate Apache 2.0 and MIT respectively) without separate conversion license declarations. [GGML](https://huggingface.co/ggerganov/whisper.cpp) lists MIT. Check any future redistribution separately. Runtime notices ship with the page.

## Candidate assessment

* [browser-whisper 2.0.0](https://github.com/tanpreetjolly/browser-whisper/tree/12eacdafa464f82c07fb658c2363b60ed72e60a8) accepts Float32 PCM, reuses its worker, supports cancellation, OPFS and preset quantization. Its catalogue omits full Large V3. Its automatic provider plan, hidden revision, preset component choices and lack of an explicit thread budget limit a fair comparison and Hydra scheduling. The local test redirected the wrapper's main URLs and ORT CDN to identical pinned bytes. Public wrapper runs use upstream defaults. The VAD approach supplies finite utterances. No continuous commitment guarantee follows from an async segment iterator.
* Direct Transformers.js 4.3.1 with ORT Web 1.31.0-dev.20260914-8d85527a0 exposes revision, device, dtype and worker-global thread configuration. Mixed component placement, FP16, Q4 and Q4F16 remain open. The browser page checks for GPU queue submissions during explicit WebGPU calls and rejects observed fallback. Submissions alone do not rule out CPU operators. Check physical hardware and profile dispatches separately.
* [whisper.cpp](https://github.com/ggml-org/whisper.cpp/tree/c331e9ca30b539cb5104150cabd654b6d6cd011c) includes a ggml WebGPU backend. Its sample WebAssembly target sets a 2,000 MB maximum with pthreads. The actual tests use [@fugood/node-whisper-wasm 1.2.0-rc.3](https://github.com/mybigday/whisper.node/tree/b474a15d218825d2e8d5acecf5140680db760cab), a different packaged build. Its WebGPU build probe returned true. That is not GPU inference evidence.
* The original Hydra feasibility work at e9ed44318f97b095a4352b535125d9e78afc4cf7 includes native concurrent ASR. No equivalent two-model browser qualification was found. No matching public dialogue fixture was found in audio-fusion at 0ad3ba1c97972896ebe5b3d9688ebb479e770c5c. No private D&D data used.
* sherpa-onnx remains untested as a secondary browser alternative. faster-whisper/CTranslate2 is a native reference only. WhisperStreaming, SimulStreaming and WhisperLiveKit inform possible stable-prefix, attention and VAD policies. They are not candidates for a standalone browser engine. Overlap and repeated confirmation consume extra compute, so no policy comparison was attempted on profiles already behind on isolated clips.

## Reproduction

1. Open [Pages](https://hydra-mesh.github.io/transcription/) in a clean browser profile, record laptop model, power mode, OS, browser and GPU separately. Keep the tab visible. Use Feasibility and run one configuration at a time. Compare direct Q8 Turbo then full, wrapper Q8 Turbo auto, and both cpp Q5_0 models. Test explicit CPU and WebGPU separately. Avoid simultaneous model loads. Repeat with the same cache and check cache metadata and network traffic. Do not equate another run with a cache hit.
2. On profiles with headroom, select Holdout then Paced replay. Replay releases clips at their cumulative end times over four cycles, commits whole clips, and stops above 60 s unprocessed lag. Inspect per-clip lag and p95 relative to clip end. Known utterance boundaries make this an optimistic baseline. It cannot measure arbitrary window cuts. Repeat with a separately started, documented Hydra LLM, same model, precision, context, prompt rate and GPU placement. The external-load selector labels a run only. Export JSON after each series. Record actual provider and GPU activity before qualifying a profile. No recordings or transcripts are exported.
3. For the Linux measurements use Node 24, Python 3.12, curl and system Chromium. Run from repository root with ample disk and memory. The mirror script binds loopback and downloads only missing selected assets. Run serially. The optional synthetic ZIP is supplied separately to the owner, outside git. Omit its argument for FLEURS alone.

```sh
npm ci --ignore-scripts
npm test
npm run build
python3 -m pip install playwright==1.62.0 psutil==7.2.2
python3 research/replay.py direct large-v3-turbo
python3 research/replay.py direct large-v3
python3 research/replay.py cpp large-v3-turbo
python3 research/replay.py cpp large-v3-turbo --reload
for m in large-v3 large-v3-turbo; do
  python3 research/replay.py direct "$m" --threads 4 --synthetic /path/to/unzipped
  python3 research/replay.py cpp "$m" --threads 4 --synthetic /path/to/unzipped
  python3 research/replay.py direct "$m" --threads 4 --llm
done
python3 research/replay.py wrapper large-v3-turbo --threads 4 --synthetic /path/to/unzipped
```

The wrapper uses runtime defaults even when the harness enables isolation. The harness is a reproduction aid, not part of the production API. Use a fresh build directory separate from the public deployment. Never publish .replay.

## Follow-up • laptop CPU comparison

The original root page still runs single-threaded on GitHub Pages. [Parallel mode](https://hydra-mesh.github.io/transcription/parallel/) registers a service worker restricted to that subdirectory. It adds COOP and COEP to same-scope documents and workers, including the ONNX pthread workers. It stores no requests. The page reloads once. Check for **Isolated** before measuring. Export before leaving and use **Remove test service worker** to unregister it. Browsers without isolation retain a single-thread path.

On the i7-1360P, keep power mode, cooling, browser and background activity constant. Start with direct Turbo Q8, forced WASM and four threads. Compare 1, 3, 4, 6 and 8 requested threads serially. Repeat the best settings with full Q8. Use **Joined** for the same three Dutch and three English clips combined into one 20.52 s and one 25.08 s input (manifest indices 0/1/2 and 4/5/7). Compare **Same audio** for six separate calls with identical PCM. Window length can change both throughput and errors. The isolated-clip WER and joined WER use different alignment boundaries. Separate startup from inference and repeat in reverse order to check thermal effects. Use the existing paced replay for a separate short-window check. A long-window RTF below one alone does not qualify live latency. The benchmark cannot pin physical cores or measure CPU steal from JavaScript.

**Follow-up observation on the cloud VM.** [Joined result](parallel-result.json) from a non-isolated local HTTP origin using the scoped service worker and mirrored weights, Chromium 156, Turbo Q8. Four dedicated worker threads each accumulated between 0.91 and 0.93 CPU seconds per second in one five-second sample during inference. Dutch took 150.34 s for 20.52 s (2/53 word errors), English 119.05 s for 25.08 s (4/55). Combined RTF 5.91. This was a single exploratory run with different inputs from the two-clip screen. No paired speedup claim. A lightweight deployment check ran during the trial.

KVM exposed five vCPUs with a four-core aggregate quota. Linux reported 48.3% steal in the aggregate CPU counters across the trial (delta of field 8 divided by the summed deltas of fields 1–8 after the cpu label in /proc/stat). That is substantial scheduling interference. It neither identifies the other host workloads nor gives a correction factor for RTF. No i7-1360P measurement is available. The [live deployment](https://github.com/hydra-mesh/transcription/actions/runs/51847432451) separately passed the isolation, ONNX initialization with three helper workers, unsupported GPU and unregister checks.

## One-click laptop comparison

Open [parallel mode](https://hydra-mesh.github.io/transcription/parallel/) in Edge or Chrome and choose **Start 5 tests**. Leave the tab in the foreground. With isolation enabled, the default series uses Transformers.js and identical Joined PCM throughout. It runs Turbo Q8 WASM at 8 and 6 threads, full Q8 WASM at 4 and 8 threads, then Turbo Q4 WebGPU with 4 WASM threads. The last setting does not control GPU parallelism. WebGPU failure is recorded without silently switching to CPU.

Each test uses a new worker. The previous worker is terminated before the next test. A failed configuration or ten minutes without a worker response ends that configuration. Cancellation stops the entire series. One JSON array downloads after the series finishes, including failed entries. **Export JSON** retries the download or saves partial results after cancellation. Export before starting a new series or leaving the page. Select **Single configuration** to use the original controls.

To check the orchestration with a simulated worker, run `python3 research/test_suite.py https://hydra-mesh.github.io/transcription/parallel/`. This test exercises the real audio preparation, sequential execution, two injected failures, download, cancellation and single mode. It is not a model performance test.

## Series 2 • precision and concurrent inference

Open [Series 2](https://hydra-mesh.github.io/transcription/parallel/?series=2) and click **Start series 2**. Keep the laptop on AC power, minimize other work and keep the tab visible. Use the same power mode and repeat on each target laptop and browser. The browser requests up to four WASM threads, capped by reported logical processors, or one without isolation. WebGPU runs require a non-fallback adapter and actual queue submissions. FP16 and Q4F16 require shader-f16. Unsupported profiles are recorded separately. The browser string, isolation, logical processors and selected GPU limits provide context. They do not identify the physical CPU or guarantee GPU-only execution.

All seven screens use the same Joined input and the pinned Transformers.js runtime. Approximate decimal weight sizes below include encoder and merged decoder, excluding runtime, tokenizer, temporary copies and working memory.

| Order | Checkpoint | Backend | Precision | MB |
|---|---|---|---|---:|
| 1 | Full | WebGPU | Q4 | 1,222 |
| 2 | Full | WASM | Q4 | 1,222 |
| 3 | Turbo | WASM | Q4 | 759 |
| 4 | Turbo | WebGPU | FP16 | 1,619 |
| 5 | Turbo | WebGPU | Q4F16 | 563 |
| 6 | Turbo | WebGPU | Q4 | 759 |
| 7 | Turbo | WASM | Q8 | 1,085 |

The [additional weight manifest](precision-assets.json) records the Hub revisions, sizes and upstream LFS SHA-256 metadata. Shared files may be downloaded again when a cache write fails. The suite does not download all model variants on page open. FP32 is a reference format only. FP16 is a floating-point representation. Q8 uses eight-bit quantization. Q4 and Q4F16 both quantize selected weights to four bits and differ in floating-point precision elsewhere. These formats do not establish an accuracy ranking. Compare error counts within each checkpoint and language. Small differences on this short sample need independent confirmation.

For each backend independently, consider only completed screens with both clip RTFs below 1 and fewer edits than reference words on each clip. Select the lowest total word error count, then lowest combined RTF. Skip that backend's replay if none qualifies. Each selected profile receives four paced cycles (182.4 s of audio) with [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) generating locally in a separate single-thread CPU worker. It generates up to 32 tokens per cycle with a fixed prompt. The timer starts after one warm-up generation. The run fails if the competing worker fails, makes no further progress or reaches its time limit. Clip lag is measured from the end of the input window to its result. The p95 of eight observations is the maximum. Repetition measures performance on known boundaries, not independent accuracy or real meeting latency. This CPU workload cannot reproduce GPU contention from Hydra's production LLM.

One JSON array includes attempted screens and replays. Compare individual languages, throughput, maximum lag and LLM progress. Run the earlier series separately for thread scaling. Selection here applies only to experimental replay and never sets a production default. To test the sequence with simulated workers and time, run `python3 research/test_precision.py https://hydra-mesh.github.io/transcription/parallel/`.

## Series 3 • full Large V3, window length and WebNN

Open [Series 3](https://hydra-mesh.github.io/transcription/parallel/?series=3) and select **Start series 3** once. Keep the tab visible and use AC power. Expect about 6.25 GB of distinct weights with an empty cache. Blocks already cached from series 2 can be reused. Save the single exported whisper-series-3.json. Export JSON retries a blocked download.

| WebGPU encoder → merged decoder | Weights (decimal GB) |
|---|---:|
| Large V3 Q4F16 → Q4F16 | 0.98 |
| Large V3 FP16 → FP16 | 3.09 |
| Large V3 FP16 → Q4F16 | 1.88 |
| Large V3 Q4F16 → FP16 | 2.19 |
| Turbo FP16 → FP16 | 1.62 |
| Turbo Q4F16 → Q4F16 | 0.56 |

Each profile runs with the two joined windows from series 2, then in a second pass with the same six FLEURS utterances at their original boundaries. The short pass releases Dutch at 6.48, 4.38 and 9.66 seconds per window and English at 10.56, 8.76 and 5.76 seconds. It starts a fresh worker per profile and records each lag from scheduled window end, stopping above 60 seconds of lag. With six samples p95 equals maximum. RTF excludes loading and pacing. Compare word errors, time per window and backlog separately. Padding may leave encoder work nearly constant. These known utterance boundaries cannot measure arbitrary cuts, live speech detection or time to first partial text. No concurrent LLM in this series.

Three additional joined Turbo FP16 runs request WebNN NPU, GPU and CPU contexts independently. An unavailable worker context skips the model load. A completed run requires an observed MLContext dispatch on every clip. The browser may ignore device hints or share work with WASM. Physical NPU execution remains unverified. A rejected graph or no dispatch after context creation counts as a failure.

The final FP32 row is an untested size check. The pinned full model needs external weight files of 2,547,875,840 and 3,626,086,400 bytes, each beyond this benchmark's conservative 2 GiB per-file budget. Its combined weights exceed the 4 GiB WASM32 address space. A different loading strategy would need separate validation. The adapter's per-buffer limit alone says little about total available GPU memory. Full FP16 uses two self-contained graphs below 2 GiB each but compilation and temporary copies can still exhaust memory. See [asset metadata](precision-assets.json) and [ORT large model constraints](https://onnxruntime.ai/docs/tutorials/web/large-models.html).

Run python research/test_windows.py with the parallel page URL as argument to check sequencing, mixed dtype selection, dispatch checks and export with simulated hardware, pipeline and clock. This is a functional test only.
