# Phase 1 • paired quality experiments

The [aggregate file](probes.json) contains independent CPU diagnostics. The `cases` section describes the available corpus. Only entries in `measurements` represent completed inference. No response text or sound is included. Each key encodes checkpoint, encoder precision and merged decoder precision in that order. `q8` selects ONNX Community's `_quantized.onnx` assets. The runtime is Python ONNX Runtime 1.32.0 with CPUExecutionProvider on Linux x86-64, Intel Xeon Platinum 8370C. The operator implementation and numerical behavior can differ from WebGPU and WASM, including promotion of half-precision operations. Use browser evidence before assigning a device. Native throughput is deliberately excluded.

## What the descriptive ordering measures

The paired diagnostic uses one scripted turn pair (28 words), one Dutch joined window (65 words), and one English joined window (62 words). The observed rank gives each of these three strata equal weight. Lower mean WER ranks first. Exact ties share a rank. The pooled WER in the same record gives each word equal weight. These are explicit exploratory choices. A speaker switch and extreme recording-level changes make the English window a stress test. Avoid promoting this order to a global model preference.

The initial English result motivated an extra **gain control**. Across the three English sources the RMS amplitudes are 0.067878, 0.000417 and 0.000979. That is a 44 dB gap between the loudest and softest. The corresponding Dutch amplitudes are 0.003391, 0.002456 and 0.003480. The extra `en1-balanced` and `nl1-balanced` stimuli give each original utterance RMS 0.02 prior to concatenation, while preserving all samples, pauses, speaker order and duration. This post-hoc intervention uses known utterance boundaries. It does not show that live automatic gain control will do the same, especially during overlap. The alternative paired table replaces only the English source with its level-matched version. Report which table is in use.

`matchesBySource` splits a normalized lexical alignment at the reference utterance boundaries. `deletionsWithinTwoWordsOfJoin` counts omitted reference words in the two positions before and after each join. Neither quantity proves speaker attribution. `matchedWindowComparisons` contrasts scoring on one joined waveform against scoring the individual recordings independently. The `:ts` diagnostic uses first-token timestamp forcing, paired segments and a timestamp-mass comparison in a single pass. It omits timestamp tokens when computing text scores. It does not implement a long-form seek loop.

### Broader paired read speech

The `balancedReadSpeech` section requires all 16 joined windows with utterance RMS 0.02. Group the eight windows in each language, sum word errors and divide by that language's word count. The mean of Dutch and English WER gives both languages equal influence. Only compare complete profiles. Each pair reports the first profile's score minus the second's. Negative values favor the first. Win counts compare errors on individual windows.

The additional `postPilotReadSpeech` slice removes the first two windows from each language. Those four windows had been used for original-gain checks during development. The six remaining windows per language were untouched by that tuning step. Each resample uses six windows per language. This is a retrospective sensitivity check after seeing some broader scores. The subset is nested in the primary panel. A new locked holdout would be required for independent confirmation.

An exploratory [vocabulary panel](../../research/quality/score.py) lists five Dutch and eighteen English targets including people, places, institutions and species. The list was curated against FLEURS references after the early pilots and before decoding the rest of the balanced windows. Report exact normalized presence once per target and window. Each same-language target from another window serves as a distractor. These selected terms cannot estimate recall on unknown fantasy names. No lexical hint was provided to the model on read speech.

The descriptive 95% resampling range uses the sorted differences at zero-based indices 250 and 9,750 after 10,000 paired resamples (Python RNG seed 7419). Each resample draws eight windows with replacement within each language and uses the same draws for both profiles. Window boundaries and speakers were not sampled at random from the target activity. The small pool, shared topics and possible speaker reuse make this a sensitivity check only. Report accuracy and per-language differences separately from the short scripted probes.

## Controlled role-play follow-up

A separate owner fixture contains two controlled synthetic Belgian Dutch scenes (`gate`, 23.15 s, and `cellar`, 24.05 s). The intended scripts were checked by ear. A few short words and the fictional spellings remain ambiguous. This is a pronunciation and vocabulary probe, not representative evidence for unscripted play.

Both scenes use the same fixed list of six names and three English phrases. Across the two scripts four exact name targets and three switch targets occur. Eight name-by-scene pairs are distractors. Count distinct normalized targets present in the output, in token order for multi-word names and phrases. An unspoken name in the output counts as a false mention, once per name per scene. Prompting is evaluated within each model and waveform. No names, prompts or raw transcripts are exported. `nonemptyRawOutput` includes punctuation. `outputWords` excludes punctuation.

## Corpus and interpretation

* [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data) test split, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The frozen pool contains 16 joined windows of Dutch read speech from nl_nl and American English from en_us, 390.58 seconds total. The first listed recording of each selected prompt is used. Each window concatenates two or three utterances at original speed. Twelve individual utterances reuse the first two joined windows of each language and must never increase the independent sample count. Dutch read speech is not a substitute for spontaneous Flemish.
* The owner's separate synthetic.zip contains the two-voice role-play sample described in the [benchmark report](../BENCHMARK-REPORT.md). The 12-second Belgian Dutch script has two fictional names, one English phrase and a quieter second turn. Individual spelling errors can be homophonic. The noise version adds Gaussian noise at one quarter of the signal standard deviation (about 12 dB). The overlap version moves the second six-second turn one second earlier and sums the intersection. This tests a scheduled turn overlap. The actual share of simultaneous voiced speech was not annotated. The same script remains in chronological turn order for scoring. Silence is 12 seconds of zeros. The three speech versions are not independent.
* The input is mono 16 kHz. The local frontend pads to 30 seconds, computes 128 Slaney mel bands with a centered 400-sample periodic Hann transform and 160-sample hop, clamps log power to the top eight decades, and applies Whisper scaling. The default decodes greedily with forced language, transcription, no timestamps, configured suppression, no temperature fallback, no speech gate and a 160-token cap. Initial EOS suppression can force emission on silence. Silence results describe the complete decode policy. Cap hits stay visible. A prompt trial prepends the exact glossary “Liora, Torven, stealth check.” after the previous-text token. This provides information that would need to be known in advance. Count any repetitions of glossary terms on silent input as false positives. Do not rank prompted against unprompted as though they have the same information.
* Normalize NFC and lowercase, split on characters outside Unicode letters, marks and numbers. Count Levenshtein edits on words or concatenated characters. Ties prefer substitution, then deletion, then insertion. Divide summed edits by summed reference units within a matched language group. Silence has no denominator. Count emitted words instead. Exact name hits use token membership, the language switch requires adjacent tokens, and quiet-tail hits count the presence of two final keywords. Extra repeated bigrams count excess immediate two-word repetitions relative to the reference. This indicator cannot identify all boundary errors.
* For comparisons, require the same audio, prompts, revisions and decoding conditions. Retain per-language WER and CER, name and switch hit counts, omissions, insertions, repetition and false speech separately. A device speed measurement contributes zero to any quality score. A different graph revision, backend or decoding policy requires paired regression evidence before sharing a quality class. The small probes here can reject a hazardous condition but cannot resolve a reliable population ordering.

## Reproduction

Run from the repository root with Python 3.12, curl, a fresh work directory outside the web root and the original synthetic fixture. Linux Bash example below. Downloads are large. The stage script verifies weights using [the base manifest](../models.json) and [precision manifest](../precision-assets.json). The fixture script verifies the dialogue SHA-256. Keep a separate work directory for any changes to source, preprocessing, runtime or decoder settings. Intermediate WAVs, references, hypotheses and cached encoder outputs are local research data.

```sh
python3 -m venv /tmp/whisper-eval-venv
. /tmp/whisper-eval-venv/bin/activate
python -m pip install -r research/quality/requirements.txt
export OPENBLAS_NUM_THREADS=1
root=/tmp/whisper-phase1
work="$root/q"
python research/quality/stage.py "$root" turbo q8 q4f16 fp16
python research/quality/stage.py "$root" full q8 q4f16 fp16
python research/quality/corpus.py "$root" "$work/fixtures" /path/to/synthetic.zip
python research/quality/balance.py "$work/fixtures"
python research/quality/corpus.py "$root" "$work/fixtures" --add-only --roleplay /path/to/Hydra-Vlaamse-proeven.zip
python research/quality/test_score.py
python research/quality/test_run.py
core='dialogue dialogue:prompt nl1 en1'
python research/quality/matrix.py "$root" turbo q8/q8 --threads 3 --cases "$core"
python research/quality/matrix.py "$root" full q8/q8 --cases "$core en1:ts dialogue:ts nl1:ts"
python research/quality/matrix.py "$root" turbo q8/q4f16 q8/fp16 --cases "$core"
python research/quality/matrix.py "$root" turbo q8/q8 --cases 'en1-balanced en1:ts en1-balanced:ts dialogue:ts nl1:ts nl1-balanced'
python research/quality/matrix.py "$root" turbo q8/q8 --cases 'en1-0 en1-1 en1-2 silence silence:prompt overlap overlap:prompt noise noise:prompt nl1-0 nl1-1 nl1-2 nl2 en2'
python research/quality/matrix.py "$root" turbo q8/q8 --cases 'gate gate:gloss cellar cellar:gloss'
python research/quality/matrix.py "$root" full q8/q8 --cases 'gate gate:gloss cellar cellar:gloss en1-balanced'
scenes="$core en1-balanced gate gate:gloss cellar cellar:gloss"
for pair in q4f16/q4f16 fp16/fp16; do
  python research/quality/matrix.py "$root" turbo "$pair" --cases "$scenes" --stage encode --threads 2 --lean
  python research/quality/matrix.py "$root" turbo "$pair" --cases "$scenes" --stage decode --threads 2
  python research/quality/matrix.py "$root" full "$pair" --cases "$scenes" --stage encode --threads 2 --lean
  python research/quality/matrix.py "$root" full "$pair" --cases "$scenes" --stage decode --threads 2
done
python research/quality/matrix.py "$root" full fp16/q4f16 --cases "$scenes" --threads 2 --stage decode
read_speech=$(printf '%s ' {nl,en}{1..8}-balanced)
for checkpoint in turbo full; do
  python research/quality/matrix.py "$root" "$checkpoint" q8/q8 --cases "$read_speech"
  for pair in q4f16/q4f16 fp16/fp16; do
    python research/quality/matrix.py "$root" "$checkpoint" "$pair" --cases "$read_speech" --stage encode --threads 2 --lean
    python research/quality/matrix.py "$root" "$checkpoint" "$pair" --cases "$read_speech" --stage decode --threads 2
  done
done
python research/quality/matrix.py "$root" full fp16/q4f16 --cases "$read_speech" --threads 2 --stage decode
python research/quality/score.py "$work" "$work/probes.json"
```

A fresh run may produce additional observations when a diagnostic in the published file was incomplete. Choose subsets via the case names from the corpus. Repeated invocations resume completed cases. Keep the decoding graph from the same checkpoint when testing mixed precision. A cached encoder result is reusable only for the identical waveform and encoder.

Omit both ZIP arguments and skip the `--add-only` command to use only FLEURS and silence. Then choose cases such as `--cases 'nl1 en1 en1-balanced'`. New trials should use a fresh temporary directory. The supplied stage script preserves the local file layout used by the browser checks. Its encoder and decoder passes run in separate processes to reduce peak memory. The original Turbo Q8 core used three intra-op threads. Q4F16 and FP16 trials used two threads, except for one-thread Turbo Q4F16 broad encoding and three-thread Full FP16 broad decoding. Q8 follow-ups and mixed Q8 encoder trials used one thread. The `--lean` option disables weight prepacking, memory patterns and the CPU arena to reduce memory use. The first Turbo Q8 scripted dialogue encoder used basic graph optimization. Other runs used all graph optimizations. Concurrent diagnostics shared the host, so the timings in private runner logs should never be used for device comparisons.
