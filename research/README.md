# Choosing a Whisper browser adapter

Phase 1 research only. The owner selected **Transformers.js over ONNX Runtime Web**. See the [streaming contract](streaming/README.md) and [series 4 experiment](../bench/README.md). Choose a backend per device and workload. A GPU may be available yet slower than WASM for a given precision, or busy with the local LLM. Require a real decode before treating a profile as usable.

## What changes with the adapter?

| Path in the [benchmark](../bench/worker.js) | Control and evidence |
|---|---|
| Transformers.js 4.3.1 | Pins the model revision and selects WASM threads, WebGPU and separate encoder/decoder precision. WebNN is experimental. GPU submissions show some GPU work. They cannot rule out CPU operators. |
| ONNX Runtime Web directly | Same underlying engine with direct control over graph lifetime and allocation. The [decoder isolation test](decoder_check.py) creates one session. Full recognition would also require features, generation, cache management and text decoding. |
| browser-whisper 2.0.0 | Convenience wrapper. The tested adapter offers Turbo with automatic device selection. Its upstream revision and actual provider are harder to control. |
| whisper.cpp through @fugood/node-whisper-wasm 1.2.0-rc.3 | Separate engine and GGML Q5_0 assets. Four-thread Turbo ran at RTF 29.77 on the Linux VM versus 7.12 for direct Turbo Q8. Full failed at initialization. The different exports confound engine comparisons. |

On the [Windows laptop](../docs/BENCHMARK-REPORT.md), joined-window Turbo Q8 reached RTF 0.644–0.945 on four-thread WASM and 1.269 on WebGPU. Turbo FP16 reached 0.375–0.433 on WebGPU. Recheck under concurrent load. The [native CPU quality index](../docs/quality/INDEX.md) uses different recordings and cannot establish browser quality tiers.

## Which controls can we trust?

Audit the installed package after `npm ci --ignore-scripts`. Paths below are relative to `node_modules/@huggingface/transformers/src/`. Recheck these details on upgrades.

- **Language.** Force `nl` or `en` and `task: 'transcribe'`. Omitting language defaults to English in `models/whisper/modeling_whisper.js`. Evaluate language detection separately.
- **Segment timing.** In that same file, timestamps enable a seek loop that can re-encode remaining frames. Passing a positive `max_new_tokens` directly to generation bypasses this loop. Keep it unset when reproducing [paired browser results](../docs/lab/browser-quality.json). Treat a token cap as a separate experiment. Word timestamps also require alignment heads and attention outputs.
- **Beam search.** Keep greedy decoding. In `models/modeling_utils.js` the generation loop takes the first candidate then breaks. A two-step Node check with synthetic logits and the installed generation loop kept one history for beam counts 1, 3 and 5, even when the second branch had the better joint score. Do not expose a beam sweep on this path. Verify actual branching before comparing an alternative implementation.
- **Context.** The Whisper generator accepts `decoder_input_ids` in place of its automatic prefix. Test a complete prefix including language, task and timing controls, remove echoed input before scoring and check that cleared hints disappear. Compare approved vocabulary against no hints on the same scenes. The [native experiments](quality/run.py) provide a reference for this test.
- **Overrides.** Record effective settings alongside requests. Reject unsupported fields and preserve explicit false values. Change one variable at a time before pairing fusion and decoding changes. Never silently substitute a different model after a failed load.

## What to measure next

1. Test full FP16 session creation, then Dutch and English inference. Compare graph optimization levels and load order independently. Check actual dispatch, finite output, release and reload. Use [revisions.py](revisions.py) to distinguish changed exports.
2. Feed continuous PCM through overlapping windows. Compare 10, 20 and 30 seconds with fixed overlap. Score quiet turns, duplicate words, names, time to committed text and backlog. Divide total processing time by **new** audio duration, counting repeated work.
3. Compare 10, 30 and 60 second budgets for one sustained probe under matched load. The [current worker](../bench/probe-worker.js) stops each component after at most five timed passes. A deadline alone does not ensure sustained load. Repeat a fixed mix after warm-up, record actual busy time and compare early and late intervals. Rotate test order across runs.
4. Use [check_projection.py](check_projection.py) with [browser_quality.py](browser_quality.py) to audit forecast errors. Count false realtime admissions and incomplete probes separately. Keep synthetic estimates separate from real observations, with no automatic correction. See the [research types](contract.ts).

[Reproduction notes](../docs/PROFILING.md) · [Local CPU replay](replay.py) · [Mocked paired-window checks](test_paired.py) · [Profiler checks](test_lab.py)
