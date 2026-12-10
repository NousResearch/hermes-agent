/**
 * Live voice audio for the desktop app and the web dashboard: microphone capture, PCM playback and
 * the iOS WebKit plumbing around them. Consumers import from here; the modules are the internals.
 *
 * - `secure-context`: feature detection. Plain http:// has no getUserMedia at all, so it is told apart
 *   from a denied permission and the UI can name the real fix (HTTPS or Tailscale Serve).
 * - `unlock`: `primeLiveAudio()` creates the shared AudioContext and asks for the microphone
 *   synchronously inside the user's tap, because iOS WebKit ignores either one after an await.
 * - `resampler`: band-limited downsampling to 16 kHz whose output does not depend on how the input
 *   was split into chunks.
 * - `pcm`: PCM16LE framing, odd-byte alignment, base64 and `audio/pcm; rate=` parsing.
 * - `capture-processor`: the AudioWorklet that downmixes, resamples and frames the microphone off the
 *   main thread. It is bundled as its own asset and deliberately not re-exported; `capture` loads it.
 * - `capture`: `startPcmCapture()`, which uses the worklet and falls back to ScriptProcessorNode.
 * - `playback`: `PcmStreamPlayer`, gapless scheduled playback of the model's reply audio.
 * - `lifecycle`: pause, resume and reconnect supervision for a backgrounded or interrupted session.
 */

export { type PcmCapture, type PcmCaptureMode, startPcmCapture } from './capture'
export { type LiveAudioLifecycle, type LiveAudioLifecycleOptions, watchLiveAudioLifecycle } from './lifecycle'
export {
  base64ToBytes,
  bytesToBase64,
  floatToPcm16le,
  LIVE_FRAME_SAMPLES,
  Pcm16ByteAligner,
  Pcm16Framer,
  pcm16leToFloat,
  pcmRateFromMime
} from './pcm'
export { PcmStreamPlayer, type PcmStreamPlayerOptions } from './playback'
export { downmixToMono, LIVE_CAPTURE_RATE, StreamingDownsampler } from './resampler'
export {
  isTouchAudioDevice,
  type LiveAudioEnvironment,
  liveAudioEnvironment,
  type LiveAudioSupport,
  liveAudioSupport,
  LiveAudioUnsupportedError,
  type LiveAudioUnsupportedReason
} from './secure-context'
export {
  LIVE_MIC_CONSTRAINTS,
  type PrimedLiveAudio,
  primeLiveAudio,
  type PrimeLiveAudioOptions,
  sharedLiveAudioContext
} from './unlock'
