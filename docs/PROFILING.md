# Phase 1 • quality selection and compute measurements

[Compute lab](https://hydra-mesh.github.io/transcription/parallel/probe.html) · [Real speech](https://hydra-mesh.github.io/transcription/parallel/?series=3) · [RTF examples](../README.md#interpreting-rtf) · [Proposed contract](../research/contract.ts)

## Decision boundary

The research question is which candidates deserve a real load on each laptop. The scheduler owns eligibility, placement and failover. It can ask for more candidates if its risk budget changes. An estimated RTF of 0.9 and a sustained measurement of 0.9 under matching contention carry different evidence. Require a working session, acceptable throughput for the actual language and stride, bounded lag and sufficient resource margin. Then prefer the highest supported quality tier. Use speed or availability of a free GPU to break ties. If nothing qualifies, report the gap. A large speed advantage should never offset inferior transcription once both candidates meet the same requirements.

Keep a catalog key for model revision and export, runtime version, actual execution path, encoder and decoder precision, prompt policy, language, decoding, window and stride. Cache local costs separately with hardware, browser, isolation, WASM threads, runtime build, background load and probe version. Invalidate affected estimates on changes and after repeated drift. Backend equivalence needs output checks on paired inputs. A model's name or weight count cannot establish it.

### Evidence for ranking

- [Browser evidence](lab/browser-index.json) covers the earlier Windows tests on six FLEURS test utterances. Each matched condition receives a descriptive sample tier from equal-language mean WER. Repeats do not increase the sample size. If outcomes differ, use the worse observed pair. Speed, load, failures and unsupported targets never enter the ranking. A missing measurement has no quality score. Rebuild with python research/browser_index.py followed by the four complete exports (manual, laptop, series 2, series 3). The index omits device identifiers, timing, audio and text.
- [Linux browser results](BENCHMARK-REPORT.md) cover a smaller matched subset and direct, wrapper and whisper.cpp adapters. [Native controls](quality/README.md) independently vary precision and decoding on additional material. Keep these strata separate. CPU-native results cannot certify a browser backend.
- Before a general ranking, freeze a held-out set of separate speakers, rooms and campaigns. Reserve unseen fantasy names, negative names, quiet turns and interruption points. Report language-specific word and character edits, exact name recall and false insertions, switch accuracy, deletions at boundaries, repeated words, and false speech in silence. Check paired differences with resampling by independent session. Keep indistinguishable profiles tied, and any untested revision unranked. Treat a whole missing turn or invented speech as a separate review flag even if the mean is favorable. Neither repeated audio nor a prompt containing the answer counts as independent evidence.
- The [TypeScript file](../research/contract.ts) describes an exchange format only. It has no production implementation. The experiment dispatches browser-local events and exports a file on request. It sends nothing to a peer. Hydra can eventually use peer-network for the subset of aggregates needed for scheduling.

## Synthetic layer experiment

Open **Start profile** once. The existing [device-profiler](https://github.com/hydra-mesh/device-profiler) demo module runs on the same origin. The test requests quick mode with a 2.5 s budget and no storage benchmark. It uses reported WASM SIMD and shared-memory support, reported logical processors, and non-software adapter features. The probe checks the adapter again and requires GPU submissions for GPU samples. With no suitable GPU, there are zero GPU jobs. No speech or pretrained weights are fetched on this path. Runtime JS and WASM downloads still matter on a cold cache.

The profiler already measures scalar and SIMD affine throughput, memory touches, GPU copy and FP32 updates. The added experiment tests matrix products at Whisper dimensions, INT8 dynamic quantization, packed Q4 MatMulNBits with block size 32, FP16, FP32, softmax, attention and thread scaling. These are candidates for generic benchmarks upstream. The layer topology, token assumptions and extrapolation belong here. No other repository was modified.

Each job has a fresh worker and sequential ORT sessions. A deterministic generator emits ONNX graphs with local nonzero synthetic weights. Tensor dimensions follow the two checkpoints. Repeated tiles bound initialization cost. Each component has a separate warm-up and up to five timed passes. Output readback must produce finite, nonempty, nonzero data. The time limit includes runtime startup. Partial measurements and unsupported paths must be kept separate. The default 60 s deadline is best effort when a tab is throttled. Cancel terminates the worker. **Export JSON** recovers partial data.

| Component | Probe | Multiplier in the example |
|---|---|---|
| Encoder | 1,500 frames, width 1,280, 20 heads, full self-attention, 5,120-wide feed-forward | 32 |
| Decoder | one step, 63 past positions, one self and one cross attention, residual and feed-forward | generated tokens × 32 for full or × 4 for Turbo |
| Cross KV | one 1,280 → 2,560 projection for 1,500 frames | decoder layers, once per window |
| Vocabulary | 4,096 logits at width 1,280 | tokens × 51,866 / 4,096 |

Example component RTF divides the sum of these median times by the window duration. The UI uses 60 steps and 20 seconds of new audio, with no overlap. For an overlapping design the divisor must be new audio per stride. Compare token counts for Dutch with the actual speech task. Different decoder depths share timings only as a hypothesis. A real production cost also involves convolutions, layer normalization, token selection, prefix handling, output copies, variable caches, per-layer weights, operator fusion and runtime overhead. The probe cannot establish total memory fit, thermal stability, actual latency or numerical quality. The vocabulary projection scales only approximately. Even a submitted GPU workload may contain WASM operations.

### Calibration protocol

1. On each target browser run the lab, then the real matched profiles in series 2 and 3. Record idle and concurrent loads separately. Repeat on battery and mains where relevant. Include failures in the feasibility denominator.
2. Collect actual emitted steps, new audio seconds, busy time, session creation, cache state and observed lag. A 60-token hypothetical window alone cannot label a real measurement. Keep predicted and observed data from the same time and load regime together.
3. Fit any correction separately per runtime and backend with whole laptops held out. Report absolute RTF error, upper prediction bound coverage and the count of predictions below 1 whose measured RTF exceeds 1. Never choose a production threshold using the evaluation laptops.
4. Until that calibration holds, synthetic output only prioritizes real validation. Recheck a real model after download and under sustained traffic. The scheduler can request another subset instead of rerunning every precision. The experimental UI permits selecting a backend and a precision subset. If the decoder warm-up exceeds 75 ms or the first stage exceeds 5 s, the probe times 100 encoder queries against 1,500 keys and 100 cross-projection frames. It multiplies these two times by 15. Extra concatenation and dispatch overhead can bias this estimate high. The raw times, row counts and scale factors remain in the JSON.

## Monitoring

During the real speech benchmark, listen for **hydra:whisper** on window. Updates arrive after results, every two seconds during work, and on exit. The recent RTF divides total time over the last three windows by their audio duration. Unprocessed seconds in paced replays includes partial and in-flight windows. Unpaced input has no live backlog. Lag begins at scheduled window end. End-to-end delay also includes window formation. These experimental results do not imply segment commitment or replay recovery.

The compute lab emits **hydra:benchmark** on stage changes. Its JSON includes device-profiler monitoring while synthetic jobs run. Pressure and timing observations may be unavailable. Keep monitoring separate from ASR decisions. This phase implements no Hydra session lifecycle or cross-device broadcasting.

## Full FP16 decoder isolation

[Headless evidence](lab/decoder-wasm.json) shows that the verified 1,815,335,624-byte merged decoder loaded alone in Chromium on WASM with one thread. A local mirror served the exact pinned file. Streaming into a preallocated Uint8Array took about 151 seconds and session creation a further 149 seconds under heavy host contention. ORT reported 131 inputs and 129 outputs and released the session. These times are diagnostic only. This experiment did not run inference, test the combined encoder and decoder or reproduce the owner's WebGPU path.

The successful run used disabled graph optimizations. [Repeating with all optimizations](lab/decoder-wasm-all.json) in a fresh Chromium process, same SHA-256, runtime and streaming method, received all bytes, then failed during session creation with ORT code 6, `std::bad_alloc`. No Linux cgroup OOM kill occurred. Reproduce with `python research/decoder_check.py PATH_TO_VERIFIED_DECODER stream all`. Host pressure was uncontrolled. The comparison suggests testing graph optimization and peak allocation before blaming download size or GPU precision support.

The optional second button in the lab runs this diagnostic separately and may download 1.82 GB. Keep the first attempt on WebGPU with streaming and disabled optimization, then vary one field at a time. Compare response allocation, byte count and session creation. The browser reads the previous cache if accessible. A size check is not a cryptographic integrity check. A worker exit or navigation can prevent export. Use the same input and build for comparisons. The earlier series 3 failures do not identify their underlying cause.

Reproduce locally with npm ci --ignore-scripts, npm test and npm run build. Serve site over localhost and supply the device-profiler demo's built module at /device-profiler/device-profiler.js. Use python research/test_lab.py with the resulting /parallel/probe.html URL. For decoder-only reproduction run python research/decoder_check.py PATH_TO_VERIFIED_DECODER stream disabled. Python harnesses require Playwright and Chromium. Model metadata and upstream SHA-256 are in [precision-assets.json](precision-assets.json).

## Initial compute screen

[Chromium, Linux, WASM](lab/synthetic-wasm.json) ran during competing quality jobs on the shared Xeon. The first unscaled attempt timed out at the encoder. With the slow-device path, Q8 completed with four and one thread in the same 60 s run. Q4 stopped at the deadline. The returned status was partial. There were no Whisper weight requests. A test with GPU disabled excluded all WebGPU profiles. This is a functional result on a congested machine. The projected magnitudes are not portable. A single measured sample per expensive stage is insufficient to extrapolate stable performance or select thread counts.

## Replicating the public quality controls across browsers

Choose **Single configuration** on the parallel benchmark or open the [standard benchmark](https://hydra-mesh.github.io/transcription/). In the direct runtime select a fixed checkpoint, backend, precision and thread count. Use **Quality** under Input. The three variants share 42 FLEURS utterances in [frozen order](../bench/groups.json), extracted from the same pinned test split. Each of the 16 concatenated windows is at most 30 seconds. No private dialogue is served. Keep the decoding option fixed for the initial comparison. Export JSON after each run.

1. Joined uses the original gain, with abrupt changes at recording boundaries.
2. Matched gain uses the same joins and scales each constituent recording to RMS 0.02 using its entire waveform. This post-hoc control assumes known boundaries and cannot act as a streaming gain policy.
3. Individual uses the original recordings separately. Compare the sum of errors with joined results, holding the word denominator fixed.
4. Repeat with segment timestamps disabled to isolate decoding. The option only applies to the direct adapter.

The initial Windows six-utterance pilot has a 41.6 dB RMS range within its English window and 3.9 dB in Dutch. In the extended set five of eight English windows span more than 30 dB. A low combined WER can hide a lost quiet turn. Keep unmodified and level-matched results separate and inspect deletions. A new gain policy for actual meetings belongs in the audio evaluation with audio-fusion.

[Q4 targeted run](lab/synthetic-q4.json) completed in 38.92 s in a separate live-page check with no ONNX weight requests. A targeted request avoids losing lower-priority measurements to the shared deadline. The 42 recordings total 390.58 seconds and 972 normalized reference words. The loader check verifies sample order and denominators using simulated ASR and must be kept separate from quality results.

## Turbo export history

[Revision audit](lab/revisions.json) uses Hugging Face LFS content IDs for encoder and merged decoder files plus canonical JSON hashes. Run `python research/revisions.py` from the repository root. Across 2782fd2 → 2f3ff54 only the FP16 and Q4F16 merged decoders changed among those graphs. Results for the current versions cannot establish the quality of those older decoders. Across 2f3ff54 → 360ebcd the files have the same content IDs. Only the Transformers.js external-data setting for the unquantized encoder changed in the checked JSON. Count identical assets once, and recheck loading when the loader configuration changes. This is a file comparison. No earlier decoder was scored.

## Browser checks against the synthetic projection

The [eight matched runs](lab/projection-check.json) compare Turbo Q8 WASM 1T with a fixed assumption of three steps per audio second and the previously recorded component medians. Real RTF spanned 11.55–54.95 on the shared Linux host while native tests were running. The projection differed by −4.4% to +135.7% relative to the measured inference time. The same 12 s dialogue yielded 54.95 and 32.00 with different decoding. These data confound contention, warm-up, decoding and changes in generated token count. They provide no safe universal correction. Use the synthetic run to order trials, preserve unknowns on timeout, and validate the shortlisted profile on real speech. No physical GPU calibration exists yet.

Reproduce with `python research/browser_quality.py WORK large-v3-turbo q8 dialogue nl1 en1 overlap >run.jsonl` after building the site and staging the fixtures and pinned local mirror (see [native setup](quality/README.md)). Run `python research/check_projection.py run.jsonl`. A cold start is separate from the per-clip time. The browser test uses the direct worker with localhost model URLs and a timestamp switch. Each recording runs without and then with segment timestamps in the same worker. These paired tests share audio and are unsuitable for timing causal effects.

[Both real Chromium batches](lab/browser-quality.json) contain only metrics. The second uses `en1-balanced silence noise` in a fresh worker. Each row pair below lists word errors without / with segment timestamps.

| Input | Words | Errors |
|---|---:|---:|
| Synthetic dialogue | 28 | 3 / 3 |
| NL joined | 65 | 1 / 1 |
| EN joined | 62 | 49 / 6 |
| Dialogue overlap | 28 | 4 / 3 |
| EN gain-matched | 62 | 5 / 5 |
| Digital silence | 0 | 0 / 0 |
| Dialogue plus noise | 28 | 5 / 6 |

The balanced English result was replicated in a browser. Timing tokens helped the unbalanced English recording but added an edit on the noisy sample. The dialogue, overlap and noise rows reuse the same words and recovered one of two exact names in each run. The names field only applies to these three inputs. Silence has no WER. Do not assign voice activity or hallucination rates from one silent test.

## Selection after the paired trials

[Seven complete profiles](quality/INDEX.md) cover the 972-word level-matched set. Large V3 FP16 has the lowest mean language WER (5.89%) and the most exact vocabulary hits (17/23). It remains first when excluding the four initial windows. Its advantage over Turbo Q4F16 is only 0.19 percentage points with a paired interval spanning zero. The order of Turbo Q4F16 and Turbo FP16 reverses in the sensitivity check. Give these close candidates real-device trials. Keep the ranking attached to the corpus, frontend and decode policy. Do not copy native tiers into a browser capability record without replication.

For the owner’s laptop prioritize direct Transformers.js with Turbo FP16 and Q4F16 on WebGPU, and Turbo Q8 WASM when the GPU is busy. Compare the same audio with the LLM active before assigning a session. Revisit full FP16 after session creation works. The mixed full model is worth retesting with long windows only. For role-play the glossary improved exact name recall on every tested profile with zero observed distractor insertions. Verify glossary retention, invented names and quiet interruptions on independent real sessions. The synthetic scripts cannot settle the choice.
