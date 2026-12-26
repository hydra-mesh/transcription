/** Compile-only boundary checks. No executable consumer or ASR implementation. */
import type {
  AudioFrame, Commit, Interrupted, StreamingRecognizer, StreamOptions,
} from './contract.js'

type Assert<T extends true> = T
type Fits<X, Y> = [X] extends [Y] ? true : false
type Rejects<X, Y> = Fits<X, Y> extends false ? true : false
type Input = Parameters<StreamingRecognizer['transcribe']>[0]
type Output = ReturnType<StreamingRecognizer['transcribe']>
type Frame<T, Rate extends number = 16000> = {
  epoch: string
  startSample: number
  sampleRateHz: Rate
  pcm: T
}

export type StreamChecks = [
  Assert<Fits<AsyncIterable<Frame<Float32Array>>, Input>>,
  Assert<Fits<AsyncIterable<Frame<Int16Array>>, Input>>,
  Assert<Rejects<AsyncIterable<Frame<Float32Array, 48000>>, Input>>,
  Assert<Rejects<AsyncIterable<Frame<Uint8Array>>, Input>>,
  Assert<Rejects<AsyncIterable<Omit<AudioFrame, 'epoch'>>, Input>>,
  Assert<Rejects<AudioFrame[], Input>>,
  Assert<Rejects<Blob, Input>>,
  Assert<Rejects<{}, StreamOptions>>,
  Assert<Fits<Output, AsyncIterable<Commit | Interrupted>>>,
  Assert<Fits<AsyncIterable<Commit | Interrupted>, Output>>,
  Assert<Rejects<Interrupted, Commit>>,
  Assert<Fits<{}, Parameters<StreamingRecognizer['replaceContext']>[0]>>,
]
