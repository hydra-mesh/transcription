# Phase 1 • interface and joint evaluation design

[Hydra application issue](https://github.com/hydra-mesh/hydra/issues/1) · [Research types](../research/contract.ts) · [Paired results](quality/INDEX.md)

This is a proposed integration contract. No production runtime, defaults or storage implementation have been selected.

## Verified context

Hydra selects approved material, ranks suggestions and handles user edits. Standalone callers can supply approved text alone. The following object illustrates the input to transcription.

```ts
import type { TranscriptionContext } from '../research/contract'

const context: TranscriptionContext = {
  text: 'Torven and Maelis arrived in Waterdeep.',
  vocabulary: [
    { term: 'Maelis', priority: 1 },
    { term: 'Eldritch Blast', priority: 0.7 },
  ],
  languages: ['nl', 'en'],
}
```

All three fields are optional. Omission or an empty object at session start means no external hints. Supply a complete replacement on edit. An empty replacement clears the hints. Apply the snapshot at the next window boundary. Keep committed text intact. Clear model history derived from replaced hints and reset all history between sessions.

- `text` is background prose. Treat it as data. The adapter may select excerpts to fit the model.
- `vocabulary` contains nonempty canonical spellings, including phrases. Higher priority means retain first when space is limited. The suggested range is 0–1 with 0.5 when omitted. Reject invalid values. A pronunciation hint is optional and may be unsupported. Never substitute it for the intended spelling.
- `languages` lists expected language codes such as `nl` and `en`. These hints do not force translation or guarantee automatic language switching. A forced decoding language is a separate setting.

Transcription handles tokenization, model-specific prompt formatting and temporary decode history. Report ignored or truncated hints as counts. No app dependency, LLM or dictionary is required by this contract.

## Joint defaults and reproducible overrides

Each library should expose typed settings, its versioned defaults and a resolver for partial overrides. The integration runner reads a JSON file and passes each section as a plain object. The following is an experimental run description. Transcription fields are illustrative.

```json
{
  "audioFusion": { "output": "mixed", "latencyMs": 160 },
  "transcription": { "segmentTimestamps": true, "windowMs": 30000 },
  "profiler": { "budgetMs": 60000 }
}
```

Resolve omitted fields against the pinned version's defaults. Preserve explicit false and valid zeros. Replace arrays as a whole. Reject unknown keys, conflicting settings and unsupported combinations before scoring. Record the resolved non-sensitive configuration and the override diff. Keep callbacks, device handles and private context outside the file.

Use a shared dataset manifest with immutable audio and reference hashes, synchronized source tracks, speaker labels, time ranges, licences and separate tuning and held-out sessions. Keep dataset versions independent of runner versions. A central integration suite can run this minimum matrix on each fixture.

| Run | Audio fusion | Transcription |
|---|---|---|
| A | Current defaults | Current defaults |
| B | Proposed overrides | Current defaults |
| C | Current defaults | Proposed overrides |
| D | Proposed overrides | Proposed overrides |

Compare D with A for deployment. Compare (D − B) with (C − A) on identical speech to quantify how fusion changes the effect of decoder settings. Freeze model export, runtime, context and scorer for this comparison. Match streams using original sample positions, including gaps and the final drain. Reuse identical PCM by hash. Verify held-out sessions before updating defaults in either library. Retest both together with empty overrides.

Publish per-language WER and denominators, worst-speaker WER, quiet-turn omissions, duplicate words, exact names and distractors, silence insertions, p95 commit lag and sustained RTF. Mark absent labels as unavailable. Keep failed runs visible. Store fixture IDs, code revisions, model hashes, scorer version and aggregate metrics with each result. Keep private recordings and transcripts out of central logs.

## Profiling and persistence

Evaluate one sustained algorithm with an overridable time budget. Compare 10, 30 and 60 s on repeated, interleaved runs across devices and load conditions. Measure elapsed time, completed probes, signed and absolute prediction errors and false realtime admissions against real sessions. A timeout is unknown. Choose the shortest reliable budget from these results. The existing compute lab uses 60 s as an experimental limit.

Prefer recent real observations for a matching device, runtime, model, window policy and competing workload. Preserve prior measurements with their age and conditions. When conditions change, mark uncertainty and monitor live backlog. Keep synthetic estimates separate. Never multiply them by a correction learned from unrelated sessions. Analyze systematic bias by hardware class and load using explicitly shared, de-identified paired observations.

Hydra can load prior summaries and supply an observation callback. The application owns retention, deletion, quotas and any upload. Without a callback, keep performance history in memory for the session only. Persistence failures must not block audio processing. No storage dependency is needed. Handle large model artifacts and browser caches separately from performance history.
