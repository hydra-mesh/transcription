set -eu
mkdir -p site
cp bench/* site/
cp node_modules/@huggingface/transformers/dist/transformers.min.js site/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.{asyncify.,jspi.,}{mjs,wasm} site/
mkdir -p site/cpp
cp -r node_modules/@fugood/node-whisper-wasm/. site/cpp/
cp node_modules/browser-whisper/dist/index.js site/wrapper.js
python3 fixtures.py
cat bench/*-license.txt node_modules/browser-whisper/{LICENSE,THIRD_PARTY_NOTICES.md} node_modules/@huggingface/transformers/LICENSE >site/notices.txt
mkdir -p site/parallel
sed '/<html lang="en">/a\  <base href="../" />' bench/index.html > site/parallel/index.html
mv site/isolate.js site/parallel/isolate.js
cp -r site/worker.js site/ort-* site/cpp site/wrapper.js site/transformers.min.js site/parallel/
cp research/load.js site/parallel/load.js
cp node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs site/parallel/
cp bench/{probe-worker,synthetic}.js site/parallel/
cp bench/diagnose.js site/parallel/
cp bench/{probe.html,lab.js,estimator.js} site/parallel/
# The lab uses the org's existing device-profiler demo module on the same origin.
# For local development place that built module at /device-profiler/device-profiler.js.
cp bench/{fp16.html,fp16.js,fp16-worker.js,series5.js,series5.html} site/parallel/
# The lab hooks the exact session factory in the pinned browser bundle.
bundle=node_modules/@huggingface/transformers/dist/transformers.js
grep -q 'var InferenceSession2 = ONNX.InferenceSession;' "$bundle"
cp "$bundle" site/parallel/transformers-fp16.js
printf '\n// Hydra phase 1 exposes the session factory for sequential graph loading.\nexport { InferenceSession2 as LabSession };\n' >> site/parallel/transformers-fp16.js
# The series 6 worker uses the pinned model's own forward pass and cache helpers.
printf '\nexport { encoder_forward as labEncode, getPastKeyValues as labCache };\n' >> site/parallel/transformers-fp16.js
cp bench/{series6.html,series6.js,trace.js} site/parallel/
cp research/series6/{cpu.json,*.bin} site/parallel/
node_modules/.bin/tsc --skipLibCheck config/index.ts --target ES2022 --module ESNext --strict --outDir site/parallel/config
cp bench/{series7.html,series7.js,sweep-worker.js,plan.js,edits.js} site/parallel/
cp research/series7/{patches.bin,samples.bin} site/parallel/
