/**
 * Client-side mic capture for remote wake word.
 *
 * When the backend arms with `capture: "client"`, PortAudio runs on a headless
 * VM with no mic. The desktop opens getUserMedia here, resamples to 16 kHz
 * mono int16 frames, and pushes them via `wake.feed` so openWakeWord still
 * runs server-side without requiring a server sound device.
 */

import { bytesToBase64 } from './base64'

const TARGET_RATE = 16_000
const DEFAULT_FRAME = 1280 // 80 ms @ 16 kHz — matches speech/wake_word/listener.py

// Health-monitor tuning for the continuous capture chain. A platform capture
// failure (macOS PLAS IPC delegate error → StopSourceOnError, #119089) leaves
// getUserMedia resolved but the PCM dead: ended track, halted callbacks, or
// endless digital zeros. Without a watchdog the ear shows "listening" forever
// and the gateway detector can never fire.
/** Only exact digital zeros mark a dead chain: noise-suppressed and gated mics idle
 *  near -100 dBFS in a quiet room, below any usable level threshold. */
const SILENCE_PEAK = 0
/** ~8 s of digital zeros at 80 ms/frame before the ear is declared deaf. */
const DEFAULT_SILENCE_FRAMES = 100
const DEFAULT_STALL_TIMEOUT_MS = 3000
const DEFAULT_MAX_FEED_FAILURES = 5
/** The backend's wake.feed body cap (speech/wake_word: 2 s of 16 kHz int16 mono). */
const MAX_FEED_BYTES = 64_000
/** Frames a feed waits to gather while another is in flight (an idle socket sends each frame at once). */
const MIN_FRAMES_PER_FEED = 4
const DEFAULT_MAX_IN_FLIGHT = 3
/** Unsent audio kept while the backend lags; older audio is dropped past it. */
const DEFAULT_MAX_BACKLOG_MS = 6000
/** Under this peak a frame is quiet (a noise-suppressed room idles at ~4e-5). */
const QUIET_PEAK = 0.001
/** Quiet audio still sent after the last non-quiet frame: covers the detector's ~1.5 s window and
 *  the pauses inside a phrase. Past it a quiet room sends nothing (it streamed ~43 KB/s forever). */
const QUIET_TAIL_MS = 2000
/** Quiet audio held back and sent just before the next non-quiet frame, as the phrase's lead-in. */
const QUIET_PRE_ROLL_MS = 1000

/** wake.feed was refused or failed: the link to the backend, not the microphone. `reason` is the
 *  last refusal's (`not_owner`: another surface holds the listener), null when the calls threw. */
export class WakeFeedError extends Error {
  constructor(
    message: string,
    readonly reason: null | string
  ) {
    super(message)
  }
}

export type WakeFeedRequester = (method: string, params?: Record<string, unknown>) => Promise<unknown>

export interface ClientWakeCaptureOptions {
  /** Samples per frame at 16 kHz (from wake.start response). */
  frameLength?: number
  request: WakeFeedRequester
  /**
   * Fatal capture-chain failures only (dead track, stalled graph, sustained
   * silence, refused feeds). Isolated feed RPC blips are retried silently —
   * reporting every one would flap the ear on ordinary network jitter.
   */
  onError?: (error: Error) => void
  /** Consecutive near-silent 16 kHz frames before the ear is declared deaf. */
  silenceFramesThreshold?: number
  /** ms without an onaudioprocess callback before the graph is declared stalled. */
  stallTimeoutMs?: number
  /** Consecutive rejected/failed wake.feed calls before escalating. */
  maxConsecutiveFeedFailures?: number
  /** wake.feed calls allowed on the socket at once. */
  maxInFlight?: number
  /** ms of unsent audio buffered while the backend lags before the oldest is dropped. */
  maxBacklogMs?: number
  /**
   * Every resampled 16 kHz frame (silent frames INCLUDED) as int16 samples,
   * before the feed queue — the retention feed for the first-utterance
   * handoff. The feed queue drops old frames under latency and skips silence;
   * this callback must see all of it so the retained window is gapless.
   */
  onFrame?: (frame: Int16Array) => void
}

export interface ClientWakeCaptureHandle {
  stop: () => void
  readonly active: boolean
  /** Stop feeding `wake.feed` WITHOUT stopping the mic: a valid wake hands
   *  the stream to the first-utterance lease, which needs the same capture
   *  chain to keep producing samples. Idempotent; `stop()` remains the full
   *  teardown. */
  pauseFeed: () => void
  /** The latest completed `wake.feed` round trip in ms — how far the detection
   *  event lags what was said. The wake look-back adds this to its base window
   *  so the first utterance after the phrase is kept when the backend is slow.
   *  `null` before any feed lands. */
  feedRoundTripMs: () => null | number
}

/**
 * Phase-carrying box downsampler. Both the unconsumed input samples AND the
 * fractional source phase carry across callbacks, so every output sits on the
 * same source grid no matter how the input is blocked: per-block floor() alone
 * drops the fractional residue (~3 input samples per 4096-sample block at
 * 44.1 kHz), and that drift distorts the pacing of a retained recording even
 * though the detector never noticed. Each output still averages exactly the
 * source window the old per-block math used on its first block.
 */
function createDownsampler(): (input: Float32Array, inputRate: number) => Float32Array {
  let carry: Float32Array = new Float32Array(0)
  // Exact source position of the next output, relative to `carry[0]`.
  let phase = 0

  return (input, inputRate) => {
    if (inputRate === TARGET_RATE) {
      return input
    }

    if (inputRate <= 0) {
      return new Float32Array(0)
    }

    const ratio = inputRate / TARGET_RATE
    let merged = input

    if (carry.length > 0) {
      merged = new Float32Array(carry.length + input.length)
      merged.set(carry, 0)
      merged.set(input, carry.length)
    }

    const outLen = Math.floor((merged.length - phase) / ratio)
    const out = new Float32Array(outLen)

    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(phase + i * ratio)
      const end = Math.min(merged.length, Math.floor(phase + (i + 1) * ratio))
      let sum = 0
      let count = 0

      for (let j = start; j < end; j++) {
        sum += merged[j] ?? 0
        count++
      }

      out[i] = count > 0 ? sum / count : 0
    }

    const consumed = Math.floor(phase + outLen * ratio)

    carry = merged.subarray(consumed)
    phase = phase + outLen * ratio - consumed

    return out
  }
}

/** Float samples → int16 values (the retention ring's currency). */
function floatToInt16(input: Float32Array): Int16Array {
  const out = new Int16Array(input.length)

  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i] ?? 0))
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff
  }

  return out
}

function floatToInt16LE(input: Float32Array): ArrayBuffer {
  const buf = new ArrayBuffer(input.length * 2)
  const view = new DataView(buf)

  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i] ?? 0))
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }

  return buf
}

/**
 * Start streaming the default microphone to `wake.feed`.
 * Returns a handle whose `stop()` ends tracks + audio graph.
 */
export async function startClientWakeCapture(options: ClientWakeCaptureOptions): Promise<ClientWakeCaptureHandle> {
  const frameLength = Math.max(160, Math.trunc(options.frameLength || DEFAULT_FRAME))
  const audioWindow = window as Window & { webkitAudioContext?: typeof AudioContext }
  const AudioContextCtor = window.AudioContext || audioWindow.webkitAudioContext

  if (!AudioContextCtor) {
    throw new Error('AudioContext unavailable for client wake capture')
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('getUserMedia unavailable for client wake capture')
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true
    },
    video: false
  })

  // getUserMedia can resolve with a stillborn stream (no audio track, or an
  // already-ended one after a platform capture error). Starting the graph on
  // that feeds the detector silence forever — fail loudly instead (#119089).
  const audioTracks = stream.getAudioTracks()

  if (audioTracks.length === 0 || audioTracks.every(track => track.readyState === 'ended')) {
    stream.getTracks().forEach(track => track.stop())

    throw new Error('microphone track unavailable for client wake capture')
  }

  const silenceFramesThreshold = Math.max(1, Math.trunc(options.silenceFramesThreshold ?? DEFAULT_SILENCE_FRAMES))
  const stallTimeoutMs = Math.max(250, options.stallTimeoutMs ?? DEFAULT_STALL_TIMEOUT_MS)
  const maxFeedFailures = Math.max(1, Math.trunc(options.maxConsecutiveFeedFailures ?? DEFAULT_MAX_FEED_FAILURES))
  const maxInFlight = Math.max(1, Math.trunc(options.maxInFlight ?? DEFAULT_MAX_IN_FLIGHT))
  const maxBacklogMs = Math.max(500, options.maxBacklogMs ?? DEFAULT_MAX_BACKLOG_MS)

  const context = new AudioContextCtor()
  const source = context.createMediaStreamSource(stream)
  // ScriptProcessor is deprecated but widely available and simple for PCM export.
  // Buffer size 4096 keeps callback rate reasonable on desktop.
  const processor = context.createScriptProcessor(4096, 1, 1)
  const mute = context.createGain()
  mute.gain.value = 0

  const downsample = createDownsampler()
  let pending = new Float32Array(0)
  let stopped = false
  let failed = false
  let feedPaused = false
  let silentFrames = 0
  let feedFailures = 0
  let stallTimer: ReturnType<typeof setTimeout> | undefined
  // Recent wake.feed round trips (ms): the wake look-back adds the latest one
  // to its base window, so a slow backend still keeps the first utterance.
  const feedRoundTrips: number[] = []
  const FEED_RTT_WINDOW = 5

  const handle: ClientWakeCaptureHandle = {
    get active() {
      return !stopped
    },
    stop() {
      if (stopped) {
        return
      }

      stopped = true
      queue.length = 0

      if (stallTimer !== undefined) {
        clearTimeout(stallTimer)
        stallTimer = undefined
      }

      try {
        processor.disconnect()
        source.disconnect()
        mute.disconnect()
      } catch {
        // ignore
      }

      void context.close().catch(() => undefined)
      stream.getTracks().forEach(t => t.stop())
    },
    pauseFeed() {
      // The wake landed: detector feeding stops, the mic does not. The
      // handoff's retained window plus this stream's continued samples are
      // the first utterance; a silence watchdog trip here would kill a
      // perfectly quiet user mid-handoff, so it rests too (the stall timer
      // and track-ended checks still cover a dead capture chain).
      feedPaused = true
      queue.length = 0
    },
    feedRoundTripMs: () => (feedRoundTrips.length === 0 ? null : feedRoundTrips[feedRoundTrips.length - 1])
  }

  // Fatal capture-chain failure: tear the graph down exactly once and report.
  // stop() is idempotent, so late track-ended events after a manual stop stay silent.
  const fail = (error: Error) => {
    if (failed || stopped) {
      return
    }

    failed = true
    handle.stop()
    options.onError?.(error)
  }

  const armStallTimer = () => {
    if (stopped || failed) {
      return
    }

    if (stallTimer !== undefined) {
      clearTimeout(stallTimer)
    }

    stallTimer = setTimeout(() => {
      fail(new Error('client wake capture stalled: no microphone audio callbacks — the OS capture chain may have died'))
    }, stallTimeoutMs)
  }

  // A platform capture error (macOS StopSourceOnError) ends the track after a
  // successful getUserMedia. Without this the graph feeds zeros forever.
  for (const track of audioTracks) {
    track.onended = () => {
      fail(new Error('microphone track ended during client wake capture — the OS capture chain may have died'))
    }
  }

  const frameMs = (frameLength / TARGET_RATE) * 1000
  // wake.feed refuses a body over 64 000 bytes (2 s of int16 16 kHz), so one batch stays under it.
  const maxFramesPerFeed = Math.max(1, Math.floor(MAX_FEED_BYTES / (frameLength * 2)))
  const maxBacklogFrames = Math.max(maxFramesPerFeed, Math.ceil(maxBacklogMs / frameMs))
  // Audio not yet sent, oldest first. Feeds are pipelined: up to maxInFlight ride the socket at
  // once (the backend serves one connection's requests in arrival order, so PCM stays in order),
  // and a backlog rides out in bigger batches. Awaiting each round trip before the next capped
  // throughput at one batch per RTT, so a backend slower than real time lost audio mid-word.
  const queue: Float32Array[] = []
  let inFlight = 0
  let droppedFrames = 0

  const noteFeedResult = (accepted: boolean, reason: string | null) => {
    if (stopped || failed) {
      return
    }

    if (accepted) {
      feedFailures = 0

      return
    }

    // The server dropped our PCM (lease lost, wrong owner, detector gone).
    // One blip is ordinary network jitter; a run of them means the ear is
    // armed but permanently deaf — escalate instead of staying "listening".
    feedFailures += 1

    if (feedFailures >= maxFeedFailures) {
      fail(
        new WakeFeedError(
          reason === 'not_owner'
            ? 'another surface is using the wake word'
            : `client wake capture deaf: wake.feed refused ${feedFailures} consecutive frames` +
                (reason ? ` (${reason})` : '') +
                ' — re-toggle the ear to re-arm',
          reason
        )
      )
    }
  }

  const sendBatch = async (batch: Float32Array[]) => {
    inFlight += 1
    const sentAt = Date.now()

    try {
      const merged = new Float32Array(batch.length * frameLength)
      batch.forEach((frame, i) => merged.set(frame, i * frameLength))

      const result = (await options.request('wake.feed', {
        pcm: bytesToBase64(floatToInt16LE(merged)),
        sample_rate: TARGET_RATE
      })) as { fed?: boolean; reason?: string | null } | null | undefined

      feedRoundTrips.push(Date.now() - sentAt)

      if (feedRoundTrips.length > FEED_RTT_WINDOW) {
        feedRoundTrips.shift()
      }

      // Absent on older backends that predate the {fed} envelope — only an
      // explicit fed:false counts as a refusal. Thrown RPC errors land below.
      noteFeedResult(!result || result.fed !== false, result?.reason ?? null)
    } catch {
      // Keep feeding later frames; one failed RPC should not freeze the ear.
      noteFeedResult(false, null)
    } finally {
      inFlight -= 1
      pump()
    }
  }

  // Idle socket: send at once (a backend answering within a frame gets one RPC per 80 ms frame).
  // Feeds already in flight: wait for 4 frames, so a slow round trip carries batches, not frames.
  function pump() {
    while (!stopped && !failed && !feedPaused && inFlight < maxInFlight && queue.length > 0) {
      if (inFlight > 0 && queue.length < MIN_FRAMES_PER_FEED) {
        return
      }

      void sendBatch(queue.splice(0, maxFramesPerFeed))
    }
  }

  const enqueueFrame = (frame: Float32Array) => {
    if (stopped || feedPaused) {
      return
    }

    queue.push(frame)

    // Bounded by audio time, not frame count: past maxBacklogMs of unsent audio the backend
    // cannot catch up, so the oldest unsent audio goes and what remains stays one contiguous run.
    if (queue.length > maxBacklogFrames) {
      const drop = queue.length - maxBacklogFrames
      queue.splice(0, drop)

      if (droppedFrames === 0) {
        console.warn(`[wake] backend is slower than real time: dropping unsent audio older than ${maxBacklogMs} ms`)
      }

      droppedFrames += drop
    }

    pump()
  }

  // Quiet frames around and inside a phrase are sent: the detector scores a continuous ~1.5 s
  // window, and dropping every quiet frame spliced the loud fragments together so the phrase never
  // scored (#148101). A quiet room past the tail sends nothing; the last second of it is held and
  // sent ahead of the next sound, so a phrase always arrives with its lead-in.
  const tailFrames = Math.ceil(QUIET_TAIL_MS / frameMs)
  const preRollFrames = Math.ceil(QUIET_PRE_ROLL_MS / frameMs)
  const preRoll: Float32Array[] = []
  let framesSinceSound = Infinity

  const sendOrHold = (frame: Float32Array, sound: boolean) => {
    if (sound) {
      preRoll.splice(0).forEach(enqueueFrame)
      framesSinceSound = 0
      enqueueFrame(frame)

      return
    }

    framesSinceSound += 1

    if (framesSinceSound <= tailFrames) {
      enqueueFrame(frame)

      return
    }

    preRoll.push(frame)

    if (preRoll.length > preRollFrames) {
      preRoll.shift()
    }
  }

  processor.onaudioprocess = event => {
    if (stopped || failed) {
      return
    }

    armStallTimer()

    const input = event.inputBuffer.getChannelData(0)
    const at16k = downsample(input, context.sampleRate)
    // Append to pending and emit full frames
    const merged = new Float32Array(pending.length + at16k.length)
    merged.set(pending, 0)
    merged.set(at16k, pending.length)
    let offset = 0

    while (offset + frameLength <= merged.length) {
      const frame = merged.subarray(offset, offset + frameLength)
      offset += frameLength

      // Retention sees EVERY frame (silent ones too) before the feed queue,
      // so the handoff's window is gapless regardless of feed timing.
      options.onFrame?.(floatToInt16(frame))

      // A dead capture chain delivers endless digital zeros. Live mics never
      // do, even when noise suppression pushes their floor near -100 dBFS, so
      // a long run of zeros means the detector is being fed silence (#119089).
      let peak = 0

      for (let i = 0; i < frame.length; i++) {
        const abs = Math.abs(frame[i] ?? 0)

        if (abs > peak) {
          peak = abs
        }
      }

      if (peak <= SILENCE_PEAK) {
        silentFrames += 1

        // Silence is only "deaf" while the detector is being fed — during a
        // wake handoff a quiet user is ordinary, not a dead capture chain.
        if (!feedPaused && silentFrames >= silenceFramesThreshold) {
          fail(
            new Error(
              'client wake capture hears only silence — the microphone delivers no audio; check OS mic access and re-toggle the ear'
            )
          )

          return
        }
      } else {
        silentFrames = 0
      }

      sendOrHold(new Float32Array(frame), peak >= QUIET_PEAK)
    }

    pending = merged.subarray(offset)
  }

  source.connect(processor)
  processor.connect(mute)
  mute.connect(context.destination)

  if (context.state === 'suspended') {
    await context.resume().catch(() => undefined)
  }

  armStallTimer()

  return handle
}
