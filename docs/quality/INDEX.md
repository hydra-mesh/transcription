# Paired quality index · phase 1

[Protocol and reproduction](README.md) · [Raw counts and paired intervals](probes.json) · [Browser results](../BENCHMARK-REPORT.md)

These native Linux CPU measurements isolate model differences using the same offline gain control and greedy decoding. They do not measure throughput or validate a browser path. The unit of comparison is the same 16 windows from 42 recordings. NL and EN contribute equally. Lower WER is better. The final column excludes the first two windows of each language as a sensitivity check on the choice of examples. It is a subset, not independent validation.

| Observed rank | Model and precision | NL WER | EN WER | Mean WER | Edits / 972 | Vocabulary / 23 | Deletions near joins | Mean on 12 windows |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Large V3 FP16 | 6.26% | 5.52% | 5.89% | 57 | 17 | 1 | 5.81% |
| 2 | Large V3 Q8 | 6.71% | 5.33% | 6.02% | 58 | 16 | 1 | 6.12% |
| 3 | Turbo Q4F16 | 6.26% | 5.90% | 6.08% | 59 | 14 | 0 | 6.03% |
| 4 | Turbo FP16 | 6.04% | 6.29% | 6.16% | 60 | 14 | 0 | 5.96% |
| 5 | Large V3 FP16 → Q4F16 | 6.49% | 5.90% | 6.20% | 60 | 15 | 1 | 6.21% |
| 6 | Large V3 Q4F16 | 6.94% | 5.90% | 6.42% | 62 | 15 | 1 | 6.52% |
| 7 | Turbo Q8 | 7.38% | 6.48% | 6.93% | 67 | 14 | 1 | 7.04% |

## Uncertainty

Each comparison gives the mean WER difference in percentage points, first minus second. Negative favors the first. The central 95% resampling range uses paired windows within each language. These exploratory intervals are unadjusted for multiple comparisons, and speakers may recur. Treat small rank differences cautiously.

| First | Second | Difference | Lower | Upper | Wins / ties / losses for first |
|---|---|---:|---:|---:|---:|
| Large V3 FP16 | Large V3 FP16 → Q4F16 | -0.30 | -0.61 | +0.00 | 3 / 13 / 0 |
| Large V3 FP16 | Large V3 Q4F16 | -0.53 | -0.90 | -0.20 | 5 / 11 / 0 |
| Large V3 FP16 | Large V3 Q8 | -0.13 | -1.15 | +1.22 | 6 / 6 / 4 |
| Large V3 FP16 | Turbo FP16 | -0.27 | -1.45 | +1.12 | 8 / 4 / 4 |
| Large V3 FP16 | Turbo Q4F16 | -0.19 | -1.39 | +1.22 | 8 / 4 / 4 |
| Large V3 FP16 | Turbo Q8 | -1.04 | -1.68 | -0.38 | 9 / 6 / 1 |
| Large V3 FP16 → Q4F16 | Large V3 Q4F16 | -0.22 | -0.54 | +0.00 | 2 / 14 / 0 |
| Large V3 FP16 → Q4F16 | Large V3 Q8 | +0.17 | -0.91 | +1.53 | 5 / 6 / 5 |
| Large V3 FP16 → Q4F16 | Turbo FP16 | +0.03 | -1.19 | +1.40 | 6 / 5 / 5 |
| Large V3 FP16 → Q4F16 | Turbo Q4F16 | +0.11 | -1.12 | +1.48 | 6 / 5 / 5 |
| Large V3 FP16 → Q4F16 | Turbo Q8 | -0.73 | -1.46 | -0.01 | 7 / 7 / 2 |
| Large V3 Q4F16 | Large V3 Q8 | +0.40 | -0.67 | +1.71 | 3 / 8 / 5 |
| Large V3 Q4F16 | Turbo FP16 | +0.26 | -1.10 | +1.78 | 6 / 5 / 5 |
| Large V3 Q4F16 | Turbo Q4F16 | +0.34 | -1.01 | +1.85 | 6 / 4 / 6 |
| Large V3 Q4F16 | Turbo Q8 | -0.51 | -1.38 | +0.39 | 7 / 6 / 3 |
| Large V3 Q8 | Turbo FP16 | -0.14 | -1.23 | +1.13 | 7 / 6 / 3 |
| Large V3 Q8 | Turbo Q4F16 | -0.06 | -1.05 | +1.14 | 7 / 5 / 4 |
| Large V3 Q8 | Turbo Q8 | -0.91 | -2.39 | +0.16 | 7 / 7 / 2 |
| Turbo FP16 | Turbo Q4F16 | +0.08 | -0.36 | +0.51 | 2 / 11 / 3 |
| Turbo FP16 | Turbo Q8 | -0.77 | -1.93 | +0.04 | 4 / 11 / 1 |
| Turbo Q4F16 | Turbo Q8 | -0.84 | -2.03 | +0.01 | 5 / 10 / 1 |

## Synthetic Belgian Dutch role-play

Two scenes with 122 scripted words, four fictional names and three English phrases. Each arrow compares no glossary with the same shared glossary. The distractors are names absent from that scene. Keep these diagnostic results separate from read speech.

| Profile | Edits | Exact names / 4 | Phrases / 3 | Distractors / 8 |
|---|---:|---:|---:|---:|
| Large V3 FP16 | 17 → 11 | 0 → 3 | 2 → 3 | 0 → 0 |
| Large V3 FP16 → Q4F16 | 17 → 11 | 0 → 3 | 2 → 3 | 0 → 0 |
| Large V3 Q4F16 | 17 → 11 | 0 → 3 | 2 → 3 | 0 → 0 |
| Large V3 Q8 | 19 → 13 | 0 → 3 | 2 → 3 | 0 → 0 |
| Turbo FP16 | 15 → 11 | 1 → 3 | 2 → 3 | 0 → 0 |
| Turbo Q4F16 | 15 → 11 | 1 → 3 | 2 → 3 | 0 → 0 |
| Turbo Q8 | 14 → 11 | 1 → 3 | 2 → 3 | 0 → 0 |

Regenerate from the repository root with `python research/quality/report.py`.
