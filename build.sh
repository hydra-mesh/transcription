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
