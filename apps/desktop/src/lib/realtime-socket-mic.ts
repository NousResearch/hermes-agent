import { resampleLinear } from './live-pcm'

/**
 * The microphone of the Realtime socket engines (Grok Voice, ElevenLabs), cut into ~100 ms frames.
 *
 * Chromium's echo canceller (AEC3) mutes the near end for about the first second of double talk:
 * someone who talks over the voice loses their first words ("Actually, just the most important
 * thing" reached the server as "Most thing"), and the server's VAD hears them that much later, so
 * the reply also stops late. When none of the voice's audio reaches the mic (headphones), there is
 * nothing to cancel, so the call sends a second capture of the same mic with cancellation off
 * (noise suppression and gain control still on). `EchoRoute` decides which, from the call itself.
 */

/** ~100 ms per append (xAI guidance). */
const MIC_FRAME_MS = 100
/** int16 RMS below this is not speech (the canceller's comfort noise sits near 3). */
const QUIET_RMS = 150
/** Frames of the voice playing (cancelled track quiet) the verdict is read over: ~6 s. */
const EVIDENCE_WINDOW = 60
/** No verdict before ~2 s of the voice has played. */
const MIN_EVIDENCE = 20
/** int16 RMS of someone talking into the uncancelled track (AGC holds speech in the thousands). */
const SPEECH_RMS = 600
/** Consecutive loud frames over the voice that count as the user talking: ~200 ms. */
const SPEECH_FRAMES = 2

function rms(frame: Float32Array): number {
  let sum = 0

  for (const sample of frame) {
    sum += sample * sample
  }

  return frame.length ? Math.sqrt(sum / frame.length) * 32_768 : 0
}

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b)

  return sorted[Math.floor(sorted.length / 2)] ?? 0
}

/**
 * Which capture to send. While the voice plays and the cancelled track hears no one, the
 * uncancelled track carries only the voice's echo: quiet there means no echo path, so the
 * uncancelled track is safe to send and keeps the start of a barge-in. The median shrugs off the
 * few frames where the canceller muted a user who started talking. The route only changes between
 * words, never inside an utterance.
 */
export class EchoRoute {
  private readonly evidence: number[] = []
  private uncancelled = false

  /** True: send the uncancelled frame. */
  pick(cancelledRms: number, uncancelledRms: number, voicePlaying: boolean): boolean {
    if (voicePlaying && cancelledRms < QUIET_RMS) {
      this.evidence.push(uncancelledRms)

      if (this.evidence.length > EVIDENCE_WINDOW) {
        this.evidence.shift()
      }
    }

    const echoFree = this.evidence.length >= MIN_EVIDENCE && median(this.evidence) < QUIET_RMS

    if (echoFree !== this.uncancelled && cancelledRms < QUIET_RMS && uncancelledRms < QUIET_RMS) {
      this.uncancelled = echoFree
    }

    return this.uncancelled
  }
}

export interface RealtimeMic {
  setMuted(muted: boolean): void
  close(): void
}

const CANCELLED: MediaTrackConstraints = { autoGainControl: true, echoCancellation: true, noiseSuppression: true }
const UNCANCELLED: MediaTrackConstraints = { autoGainControl: true, echoCancellation: false, noiseSuppression: true }

/** A second capture with cancellation off, or null when the browser cannot give one. */
async function openUncancelled(): Promise<MediaStream | null> {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: UNCANCELLED })

    if (stream.getAudioTracks?.()[0]?.getSettings?.().echoCancellation === false) {
      return stream
    }

    stream.getTracks().forEach(track => track.stop())
  } catch {
    // The cancelled capture alone still works.
  }

  return null
}

export interface RealtimeMicIO {
  /** One ~100 ms frame to send. */
  onFrame: (frame: Float32Array) => void
  /** Whether the voice's audio is playing right now (the echo evidence is read only then). */
  voicePlaying: () => boolean
  /** The user is talking over the voice, read off the uncancelled track (so only with no echo
   *  path): ~0.2 s after they start, where the server's VAD takes ~0.9 s while the voice plays. */
  onTalkOver: () => void
}

/** Open the mic at `rate` Hz, cut into ~100 ms frames. */
export async function openRealtimeMic(rate: number, io: RealtimeMicIO): Promise<RealtimeMic> {
  const cancelled = await navigator.mediaDevices.getUserMedia({ audio: CANCELLED })
  const streams = [cancelled]
  let context: AudioContext | null = null
  let node: ScriptProcessorNode | null = null
  let muted = false

  const mic: RealtimeMic = {
    close: () => {
      if (node) {
        node.onaudioprocess = null
        node.disconnect()
      }

      void context?.close().catch(() => undefined)
      streams.forEach(stream => stream.getTracks().forEach(track => track.stop()))
    },
    setMuted: next => {
      muted = next

      for (const stream of streams) {
        for (const track of stream.getAudioTracks()) {
          track.enabled = !next
        }
      }
    }
  }

  if (typeof AudioContext === 'undefined') {
    return mic
  }

  const uncancelled = await openUncancelled()

  if (uncancelled) {
    streams.push(uncancelled)
  }

  try {
    context = new AudioContext({ sampleRate: rate })
    node = cutFrames(context, rate, streams, io, () => muted)
  } catch (error) {
    // `mic` never reaches the caller (a device gone mid-setup, an unsupported rate): release it here.
    mic.close()

    throw error
  }

  return mic
}

/** Wire `streams` into one processor, one channel each, that cuts ~100 ms frames for `io`. */
function cutFrames(
  audio: AudioContext,
  rate: number,
  streams: MediaStream[],
  io: RealtimeMicIO,
  muted: () => boolean
): ScriptProcessorNode {
  const channels = streams.length
  const merger = audio.createChannelMerger(channels)
  streams.forEach((stream, channel) => audio.createMediaStreamSource(stream).connect(merger, 0, channel))
  const processor = audio.createScriptProcessor(4096, channels, 1)
  const frameSamples = (rate * MIC_FRAME_MS) / 1_000
  const route = new EchoRoute()
  let carry = streams.map(() => new Float32Array(0))
  let loudRun = 0

  processor.onaudioprocess = event => {
    const merged = carry.map((tail, channel) => {
      const input = resampleLinear(event.inputBuffer.getChannelData(channel), audio.sampleRate, rate)
      const joined = new Float32Array(tail.length + input.length)
      joined.set(tail)
      joined.set(input, tail.length)

      return joined
    })

    let offset = 0

    while (merged[0].length - offset >= frameSamples) {
      offset += frameSamples

      // A disabled track is silence on both captures: it would teach the route there is no echo.
      if (muted()) {
        loudRun = 0

        continue
      }

      const [cancelledFrame, uncancelledFrame] = merged.map(samples => samples.subarray(offset - frameSamples, offset))
      const playing = io.voicePlaying()
      const uncancelledRms = uncancelledFrame === undefined ? 0 : rms(uncancelledFrame)
      const sendUncancelled = uncancelledFrame !== undefined && route.pick(rms(cancelledFrame), uncancelledRms, playing)
      loudRun = sendUncancelled && playing && uncancelledRms >= SPEECH_RMS ? loudRun + 1 : 0

      if (loudRun === SPEECH_FRAMES) {
        io.onTalkOver()
      }

      io.onFrame(sendUncancelled ? uncancelledFrame : cancelledFrame)
    }

    carry = merged.map(samples => samples.slice(offset))
  }

  // A silent sink keeps the processor running without monitoring the mic.
  const sink = audio.createGain()
  sink.gain.value = 0
  merger.connect(processor)
  processor.connect(sink)
  sink.connect(audio.destination)

  return processor
}
