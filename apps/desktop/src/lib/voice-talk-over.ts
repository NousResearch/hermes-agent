import { $bargeInEnabled } from '@/store/voice-prefs'

import { resampleLinear } from './live-pcm'
import { openVoiceMicrophone } from './voice-input-device'
import { openEchoFilter } from './voice-reference-aec'

/**
 * Talk-over detection shared by every voice engine's mic.
 *
 * Chromium's echo canceller (AEC3) mutes the near end for about the first second of double talk:
 * someone who talks over the voice loses their first words ("Actually, just the most important
 * thing" reached the server as "Most thing"), and anything listening to the cancelled capture hears
 * them that much later, so the reply also stops late. When none of the voice's audio reaches the mic
 * (headphones), there is nothing to cancel, so a second capture of the same mic runs with
 * cancellation off (noise suppression and gain control still on). `EchoRoute` decides which one to
 * trust, from the call itself.
 */

/** ~100 ms per frame (xAI guidance for its appends; the talk-over timing below counts these). */
const MIC_FRAME_MS = 100
/** int16 RMS below this is not speech (the canceller's comfort noise sits near 3). */
const QUIET_RMS = 150
/** int16 RMS of an uncancelled capture that hears nothing at all, whatever the room sounds like. */
const SILENT_RMS = 30
/** Frames of the voice playing (cancelled track quiet) the verdict is read over: ~6 s. */
const EVIDENCE_WINDOW = 60
/** No verdict before ~2 s of the voice has played. */
const MIN_EVIDENCE = 20
/** Frames without the voice (~1 s) that say what the room sounds like. */
const MIN_ROOM = 10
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

function quantile(values: readonly number[], at: number): number {
  const sorted = [...values].sort((a, b) => a - b)

  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * at))] ?? 0
}

/** The voice was silenced for talk-over this many frames ago or more: its echo has died away, so
 *  what the cancelled capture hears now is the user. */
const ECHO_GONE_FRAMES = 4
/** A talk-over the cancelled capture has not heard within this many frames was no user (~1.5 s, the
 *  time the voice stays silenced: TALK_OVER_CONFIRM_MS). */
const TALK_JUDGED_FRAMES = 14
/** False alarms after which the uncancelled capture is not trusted again in this call. */
const FALSE_ALARM_LIMIT = 2

/**
 * Which capture to trust. While the voice plays and the cancelled track hears no one, the
 * uncancelled track carries only the voice's echo: no louder than the room is without the voice
 * means no echo path, so the uncancelled track is safe to use and keeps the start of a barge-in.
 * An absolute level alone cannot tell: a softly spoken greeting echoes quietly, and the louder
 * sentences after it would then be taken for the user (#171504). The upper quartile shrugs off the
 * few frames where the canceller muted a user who started talking. The route only changes between
 * words, never inside an utterance.
 *
 * A talk-over is checked afterwards: with the voice silenced there is nothing left to cancel, so a
 * user who goes on talking is heard on the cancelled capture too. Nobody there means the voice's
 * echo (or a cough) set it off: the evidence starts over, and a second time settles it for the call.
 */
export class EchoRoute {
  private readonly evidence: number[] = []
  private readonly room: number[] = []
  private uncancelled = false
  private falseAlarms = 0
  /** Frames since the talk-over being checked; null when none is. */
  private judged: null | number = null

  /** True: trust the uncancelled frame. */
  pick(cancelledRms: number, uncancelledRms: number, voicePlaying: boolean): boolean {
    this.judge(cancelledRms)

    if (cancelledRms < QUIET_RMS) {
      const heard = voicePlaying ? this.evidence : this.room
      heard.push(uncancelledRms)

      if (heard.length > EVIDENCE_WINDOW) {
        heard.shift()
      }
    }

    const echoFree = this.echoFree()

    if (echoFree !== this.uncancelled && cancelledRms < QUIET_RMS && uncancelledRms < QUIET_RMS) {
      this.uncancelled = echoFree
    }

    return this.uncancelled
  }

  /** The uncancelled capture reported the user talking over the voice, which is silenced now. */
  talkedOver(): void {
    this.judged = 0
  }

  private echoFree(): boolean {
    if (this.falseAlarms >= FALSE_ALARM_LIMIT) {
      return false
    }

    // What the room alone sounds like on this capture. Not known yet: only total silence will do.
    const room = this.room.length >= MIN_ROOM ? quantile(this.room, 0.5) : 0
    const quiet = Math.min(QUIET_RMS, Math.max(SILENT_RMS, 2 * room))

    return (
      this.evidence.length >= (this.falseAlarms ? EVIDENCE_WINDOW : MIN_EVIDENCE) &&
      quantile(this.evidence, 0.75) < quiet
    )
  }

  private judge(cancelledRms: number): void {
    if (this.judged === null) {
      return
    }

    this.judged += 1

    if (this.judged > ECHO_GONE_FRAMES && cancelledRms >= QUIET_RMS) {
      this.judged = null
      this.falseAlarms = 0
    } else if (this.judged >= TALK_JUDGED_FRAMES) {
      this.judged = null
      this.falseAlarms += 1
      this.evidence.length = 0
      this.uncancelled = false
    }
  }
}

const UNCANCELLED: MediaTrackConstraints = {
  autoGainControl: true,
  echoCancellation: false,
  noiseSuppression: true
}

/** A second capture with cancellation off, or null when the browser cannot give one. After a switch it is
 *  opened on the very device `beside` is on. */
export async function openUncancelled(beside?: MediaStream): Promise<MediaStream | null> {
  try {
    const device = beside?.getAudioTracks?.()[0]?.getSettings?.().deviceId
    const stream = await openVoiceMicrophone(UNCANCELLED, device === 'default' ? undefined : device)

    if (stream.getAudioTracks?.()[0]?.getSettings?.().echoCancellation === false) {
      return stream
    }

    stream.getTracks().forEach(track => track.stop())
  } catch {
    // The cancelled capture alone still works.
  }

  return null
}

/** One frame's reading of the two captures. */
export interface TalkFrame {
  /** The uncancelled capture is the one to trust (no echo path). */
  uncancelled: boolean
  /** Someone is talking, read off the uncancelled capture (never while it is not trusted). */
  talking: boolean
  /** ~200 ms of talking over the audible voice, reported once per run: silence the voice now. */
  talkOver: boolean
}

export interface MicFrameIO {
  /** One ~100 ms frame: the trusted capture's samples and the talk-over reading. */
  onFrame: (frame: Float32Array, talk: TalkFrame) => void
  /** Whether the voice's audio is audible right now (the echo evidence is read only then). */
  voicePlaying: () => boolean
}

export interface MicFrames {
  close: () => void
}

/** Wire `streams` (cancelled first, then the uncancelled one if any), without the voice's echo, into
 *  one processor, one channel each, that cuts ~100 ms frames at `rate` for `io`. Muted frames are dropped. */
export function cutMicFrames(
  audio: AudioContext,
  rate: number,
  streams: MediaStream[],
  io: MicFrameIO,
  muted: () => boolean
): MicFrames {
  const channels = streams.length
  const merger = audio.createChannelMerger(channels)
  const filters = streams.map((stream, channel) => {
    const filter = openEchoFilter(audio)
    audio.createMediaStreamSource(stream).connect(filter.input)
    filter.output.connect(merger, 0, channel)

    return filter
  })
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
      const uncancelled = uncancelledFrame !== undefined && route.pick(rms(cancelledFrame), uncancelledRms, playing)
      const talking = uncancelled && uncancelledRms >= SPEECH_RMS
      // The preference gates local playback interruption, not mic delivery or echo learning.
      loudRun = talking && playing && $bargeInEnabled.get() ? loudRun + 1 : 0

      const talkOver = loudRun === SPEECH_FRAMES

      if (talkOver) {
        route.talkedOver()
      }

      io.onFrame(uncancelled ? uncancelledFrame : cancelledFrame, {
        talkOver,
        talking,
        uncancelled
      })
    }

    carry = merged.map(samples => samples.slice(offset))
  }

  // A silent sink keeps the processor running without monitoring the mic.
  const sink = audio.createGain()
  sink.gain.value = 0
  merger.connect(processor)
  processor.connect(sink)
  sink.connect(audio.destination)

  return {
    close: () => {
      processor.onaudioprocess = null
      processor.disconnect()
      filters.forEach(filter => filter.stop())
    }
  }
}

/** A voice silenced for talk-over comes back if the engine has not confirmed a barge-in by then. */
export const TALK_OVER_CONFIRM_MS = 1_500
/** A confirmed silence the engine never ends (it kept its reply going) lifts after this. */
const TALK_OVER_CONFIRMED_MAX_MS = 3_000
/** Talk-over is read at speech rate; nothing a tap reads is sent anywhere. */
const TAP_RATE = 16_000

export interface TalkOverTap {
  close(): void
}

export interface TalkOverTapIO {
  /** The voice's audio is sounding right now (not merely scheduled, not silenced). */
  voiceAudible: () => boolean
  /** ~200 ms of the user talking over the audible voice, read off the uncancelled twin. */
  onTalkOver: () => void
  /** The user muted the call: both captures read as silence, which is not "no echo". */
  muted: () => boolean
}

/**
 * Talk-over for an engine that sends its own (cancelled) capture: an uncancelled twin of the same
 * mic is opened beside `stream` only to read whether the user talks over the voice. Null when the
 * browser gives no twin (the engine's own barge-in still works, just later).
 */
export async function openTalkOverTap(stream: MediaStream, io: TalkOverTapIO): Promise<TalkOverTap | null> {
  if (typeof AudioContext === 'undefined') {
    return null
  }

  const twin = await openUncancelled(stream)

  if (!twin) {
    return null
  }

  let context: AudioContext | null = null

  const frames = {
    onFrame: (_frame: Float32Array, talk: TalkFrame) => {
      if (talk.talkOver) {
        io.onTalkOver()
      }
    },
    voicePlaying: io.voiceAudible
  }

  const release = () => {
    void context?.close().catch(() => undefined)
    twin.getTracks().forEach(track => track.stop())
  }

  try {
    context = openTapContext()
    const frameCutter = cutMicFrames(context, TAP_RATE, [stream, twin], frames, io.muted)

    return {
      close: () => {
        frameCutter.close()
        release()
      }
    }
  } catch {
    // The tap is optional: without it the engine's own barge-in still works.
    release()

    return null
  }
}

function openTapContext(): AudioContext {
  try {
    return new AudioContext({ sampleRate: TAP_RATE })
  } catch {
    return new AudioContext()
  }
}

/**
 * One talk-over silence: the voice goes quiet the moment the mic hears the user over it, and comes
 * back after TALK_OVER_CONFIRM_MS unless the engine confirms the barge-in (a cough, a door). A
 * confirmed silence holds until `release` (the engine cut its reply, or the reply ended), at most
 * TALK_OVER_CONFIRMED_MAX_MS.
 */
export class TalkOverHold {
  private readonly setSilenced: (silenced: boolean) => void
  private timer: ReturnType<typeof setTimeout> | undefined = undefined
  private held = false
  private stopListening: (() => void) | undefined = undefined

  constructor(setSilenced: (silenced: boolean) => void) {
    this.setSilenced = setSilenced
  }

  get silenced(): boolean {
    return this.held
  }

  /** The mic heard the user talking over the voice. */
  heard(): void {
    if (this.held || !$bargeInEnabled.get()) {
      return
    }

    this.held = true
    // Listen only while this is a local guess, not after the engine confirms speech.
    this.stopListening = $bargeInEnabled.listen(enabled => {
      if (!enabled) {
        this.release()
      }
    })
    this.timer = setTimeout(() => this.release(), TALK_OVER_CONFIRM_MS)
    this.setSilenced(true)
  }

  /** The engine heard words: stay quiet until `release`, but never past TALK_OVER_CONFIRMED_MAX_MS
   *  (a backchannel, "mm-hmm", that the engine does not cut its reply for). */
  confirm(): void {
    if (!this.held) {
      return
    }

    this.cancelPending()
    this.timer = setTimeout(() => this.release(), TALK_OVER_CONFIRMED_MAX_MS)
  }

  private cancelPending(): void {
    this.stopListening?.()
    this.stopListening = undefined
    clearTimeout(this.timer)
  }

  release(): void {
    this.cancelPending()
    this.timer = undefined

    if (this.held) {
      this.held = false
      this.setSilenced(false)
    }
  }
}
