# Large V3 investigation

[Start the one-click run](https://hydra-mesh.github.io/transcription/parallel/series7.html) in a browser with physical WebGPU, shader-f16 and adequate memory. Use the same profile to reuse cached files. The four graph files total 4.08 GB. This experiment stores missing weights in the Transformers cache and public results in tab session storage. No microphone, private context or automatic uploads.

## What the comparisons tell us

1. Reproduce the Dutch case and its English control. Compare browser features, identical CPU mel features and CPU hidden states under free decoding. The first unmasked scores help explain a changed word. Check the actual transcript as well. If the CPU hidden state still gives extra errors, test that boundary with the Q4F16 decoder too.
2. On the fixed CPU mel, sample both convolutions and activations, position addition and both residual additions in all 32 blocks. Compare 4,096 deterministic values per tensor, then all 1,920,000 final values. A smaller nine-output trace runs if the 69-output trace fails. Compare the trace hash with the unmodified fixed-input result. A mismatch limits interpretation. The largest sampled cosine drop determines which precision intervention runs first. It cannot identify a faulty kernel by itself.
3. [Twelve controls](../../bench/plan.js) cross FP16 and Q4F16, vary only encoder optimization and promote selected encoder operations to FP32 with casts back to FP16. The attention variant promotes the two attention products and softmax, excluding weight projections. The strongest encoder intervention is crossed with the Q4F16 decoder. If all interventions fail, use the first prioritized patch for that cross. The combined variant also promotes convolutions and mean reductions. The weights retain FP16 precision. Graph changes can affect placement or memory. GPU submissions show activity and cannot prove that every kernel ran on the GPU.
4. Rank complete pairs by the mean of NL and EN word error rates. Repeat the two leaders in fresh workers, test forced Dutch and English, timestamps, 15-second windows and overlap, then cross timestamps with per-utterance RMS matching. This level test uses known boundaries as a sensitivity check. Real Audio Fusion integration requires synchronized input tracks and a separate runner.
5. On 16 further FLEURS windows compare the plain recipe with each finalist's best decoding recipe. Aggregate edits per reference word separately for each language. An incomplete language gets no aggregate score. These recordings are separate from the screen but public and previously used in research. Treat results as exploratory. Use independent sessions before selecting production defaults.

## Reproduce the CPU reference

Use Node 24, the lockfile, Python with onnx 1.24 and the pinned FP16 encoder from [series 6](../series6/README.md). Run from the repository root with a spare file path for the instrumented model.

```sh
python research/series7/prepare.py "$ENCODER" /tmp/tapped.onnx
node research/series7/reference.mjs /tmp/tapped.onnx
for name in trace sparse conv mean softmax attention combined
do
  node research/series7/verify.mjs "$ENCODER" "$name"
done
```

The compressed prefix replacements contain graph nodes and output descriptors. The weights stay in the local model. The generator assumes the exact protobuf layout of that revision. Update the sample digest in the worker if regenerating for another reference. The native CPU check obtained a maximum absolute difference of zero at the last hidden state with all probes attached. All seven edits loaded in ONNX Runtime Node. Browser GPU support must be measured independently.

After building and serving the site, run `python research/series7/test_browser.py http://localhost:8000/parallel/series7.html "$METADATA"` with Chromium, Playwright and a directory containing the pinned Transformers model JSON files. This test injects tiny simulated sessions, including deliberate graph failures. It provides no hardware measurements.

Run `python research/series7/test_trace.py http://localhost:8000/parallel/series7.html` to verify the measurement code independently. It sends known half-precision samples through a simulated encoder and checks every probe and the final tensor in Chromium.
