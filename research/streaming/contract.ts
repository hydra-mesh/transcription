/** Phase 1 design only. A configured recognizer would own one stream at a time. */
import type { Settings, Overrides } from '../../config/index.js'
import type { TranscriptionContext } from '../contract.js'

/** One continuous mono stream. The epoch changes on a clock or privacy reset. */
export interface AudioFrame {
  readonly epoch: string
  readonly startSample: number
  readonly sampleRateHz: 16000
  readonly pcm: Float32Array | Int16Array
}

/** The first unconfirmed sample and the next commit number in this epoch. */
export interface Cursor {
  readonly epoch: string
  readonly nextSample: number
  readonly nextSequence: number
}

/** A speech segment inside one confirmed interval. End positions are exclusive. */
export interface Segment {
  readonly startSample: number
  readonly endSample: number
  readonly text: string
}

/** Consume atomically. An empty segment list can confirm silence. */
export interface Commit {
  readonly kind: 'commit'
  readonly from: Cursor
  readonly to: Cursor
  readonly segments: readonly Segment[]
}

/** Terminal discontinuity. Never advance the cursor past this event. */
export interface Interrupted {
  readonly kind: 'interrupted'
  readonly reason: 'gap' | 'overlap' | 'epoch-change' | 'capacity' | 'unstable'
  readonly cursor: Cursor
  readonly expectedSample: number
  readonly incoming: Pick<AudioFrame, 'epoch' | 'startSample'> | null
}

/** Health only. No PCM, text, context or persistent device IDs. */
export interface StreamStats {
  readonly receivedUntilSample: number
  readonly committedUntilSample: number
  readonly bufferedSamples: number
  readonly capacitySamples: number
  readonly rtf: number | null
  readonly ignoredHints: number
}

export interface StreamOptions {
  readonly resume: Cursor
  readonly signal?: AbortSignal
  readonly context?: TranscriptionContext
  /** Observe pressure while decoding. The caller decides whether to persist it. */
  readonly onStats?: (stats: StreamStats) => void
}

export interface StreamingRecognizer {
  /** Resolved once before loading. Persist alongside the integration run. */
  readonly settings: Settings
  /** Pull frames in order, flush on normal EOF and release run state on exit. */
  transcribe(
    input: AsyncIterable<AudioFrame>,
    options: StreamOptions,
  ): AsyncIterable<Commit | Interrupted>

  /** Replace the active stream's approved hints for the next new decode. */
  replaceContext(snapshot: TranscriptionContext): void

  /** Cancel any active stream and release worker and model resources. */
  dispose(): Promise<void>
}

/** Apply one recipe per stream instance. Context stays outside the recipe. */
export type CreateRecognizer = (
  transcription?: Overrides,
) => Promise<StreamingRecognizer>
