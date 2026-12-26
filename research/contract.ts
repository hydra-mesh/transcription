// Phase 1 design sketch. No runtime exports, network, scheduler or production API.
type Precision = 'fp32' | 'fp16' | 'q8' | 'q4' | 'q4f16' | 'q5_0'
type Backend = 'wasm' | 'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'webnn-cpu'
export interface ProfileKey {
  model: 'large-v3' | 'large-v3-turbo'
  modelRevision: string
  runtime: string
  requestedBackend: Backend
  encoder: Precision
  decoder: Precision
  wasmThreads: number
  language: string
  decodingRecipe: string // versioned, no actual glossary text
  windowMs: number
  strideMs: number
  concurrentLoadClass: string
}
export interface Quality {
  corpusRevision: string
  scope: 'diagnostic' | 'held-out'
  tier: number | null // only within identical corpus, rubric and scope
  words: number
  edits: number
  names?: { hits: number; total: number }
  falseSpeechWords?: number
}
export type Evidence =
  | { kind: 'unavailable' | 'untested' | 'failed'; reason: string }
  | { kind: 'synthetic'; componentRtf: number; calibration: null }
  | {
      kind: 'estimated'
      estimatedRtf: number
      upperRtf: number
      calibration: string
    }
  | {
      kind: 'measured' | 'validated'
      rtf: number
      audioSeconds: number
      p95LagMs: number | null
      observedBackend: string
    }
export interface Candidate {
  key: ProfileKey
  quality: Quality | null
  evidence: Evidence
  loadVerified: boolean
  modelBytes: number
  peakBytes: number | null
  cached: boolean | null
}
export interface Observation {
  schema: 1
  profile: {
    model: string
    device: string
    dtype: string | { encoder_model: string; decoder_model_merged: string }
    threads: number
    mode: string
    load: string
  }
  phase: string
  observations: number
  processedSeconds: number
  receivedSeconds: number | null
  unprocessedSeconds: number | null
  rtf: number | null
  recentRtf: number | null
  lastLagMs: number | null
}
export type ProfileRequest = {
  candidates: readonly ProfileKey[] // caller may supply the next subset on demand
  budgetMs: number
  signal: AbortSignal
  onCandidate: (c: Candidate) => void
}
export type ExperimentalProfile = (
  request: ProfileRequest,
) => Promise<readonly Candidate[]>

// Phase 1 application input. See docs/INTEGRATION.md for trust and lifecycle.
export interface TranscriptionContext {
  /** Approved background prose. May be longer than the model prompt. */
  text?: string
  vocabulary?: {
    /** Canonical spelling of a word or phrase. */
    term: string
    /** Relative importance from 0 to 1. Proposed default 0.5. */
    priority?: number
    /** Optional hint for adapters with pronunciation support. */
    pronunciation?: string
  }[]
  /** Expected languages, for example ['nl', 'en']. */
  languages?: string[]
}
