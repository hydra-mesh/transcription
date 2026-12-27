# Transcription settings

The [stream contract](../research/streaming/contract.ts) accepts one optional settings object when creating a recognizer. Series 7 runs the same resolver and decoding adapter today. The experimental `large-v3-lab/2` defaults use **extended** encoder optimization and leave decoder optimization disabled for memory compatibility. Series 7 explicitly preserves its original disabled control so older runs remain comparable.

The pinned opset 14 encoder can overflow during FP16 layer normalization. [ONNX Runtime #32294](https://github.com/microsoft/onnxruntime/pull/32294) enables WebGPU fusion at level 2. Our locked runtime includes the fix. Using `basic` or `disabled` bypasses it. Keep those overrides for diagnostics. Verify recognition on a known recording after changes to the model, runtime or device. A successful load alone does not establish accuracy or real-time performance.

```ts
import { defaults, resolveSettings, version, type Overrides } from './index.js'

const transcription = {
  language: 'nl', decoder: 'q4f16', segmentTimestamps: true,
  windowMs: 15000, strideMs: 2000,
} satisfies Overrides
const record = { version, transcription, resolved: resolveSettings(transcription) }
```

Pass just the runner's `transcription` section. An empty object resolves to the frozen defaults. JSON typos, null values and invalid ranges throw before loading. Explicit false and zero survive. Keep approved context and runtime callbacks in stream options. Audio Fusion owns source alignment, gain and mixing.

| Setting | Default | Scope |
| --- | --- | --- |
| encoder, decoder | fp16 each | independently fp16 or q4f16 |
| encoderOptimization, decoderOptimization | extended, disabled respectively | disabled, basic, extended or all. Some settings exceed browser memory |
| order | decoder-first | or encoder-first. Reload for any graph change |
| language | nl | or en. The pinned Transformers.js release defaults to English if omitted, so always pass the known language |
| segmentTimestamps | false | return timed segments when true |
| windowMs | 30000 | integer 1000–30000 |
| strideMs | 0 | per side, less than half the window. More overlap increases compute |
| maxNewTokens | 440 | 1–440. Small limits can truncate speech |

The lab fixes the model revision, WebGPU backend, one WASM thread, transcription task and greedy decoding. The resolver validates the recipe. A successful load and correct output still depend on the device. Diagnostic graph edits are recorded separately. For joint tests keep the same input IDs and compare defaults, each library changed alone, then both changed. Report per-language edits and reference counts before changing defaults.
