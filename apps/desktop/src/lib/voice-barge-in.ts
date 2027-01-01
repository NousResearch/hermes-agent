// Full-duplex VAD monitor: watch the mic across the agent turn — while the
// model is generating (no audio yet) AND while TTS plays — fire the moment the
// user talks over either phase, and CAPTURE what they say. Detection alone
// loses the first words — by the time sustained speech trips the trigger and a
// fresh recorder spins up, "stop, actually—" has become "actually—". So a
// MediaRecorder runs on the monitor's stream the whole time (pre-roll), and
// once tripped it keeps rolling until the user goes quiet, delivering the
// complete utterance.
//
// Phase-aware trigger (mirrors speech/voice/mode.full_duplex_listen on the
// Python surfaces):
// - The noise floor is calibrated from QUIET samples only — while no TTS audio
//   is flowing — and HELD through playback. Calibrating while the speaker is
//   audible bakes bleed into the floor and makes the trigger unreachable
//   (echoCancellation does not reliably cancel same-app playback on Windows).
// - During playback the trigger is additionally clamped up to a minimum so
//   bleed alone can't trip it, and capped so speech always remains reachable.
// - A short grace window after playback onset suppresses the start transient.
// - `voice.barge_in_threshold_multiplier` (the backend's sensitivity knob)
//   scales the quiet-floor multiplier AND the playback clamp relative to the
//   backend default, so a Bluetooth HFP headset whose mic sits below the stock
//   playback clamp can still interrupt (#117801). Unset keeps the stock levels.
// - Detection is a windowed majority (>=80% of the last SUSTAINED_MS above
//   trigger) so intra-word energy dips don't reset progress. With the
//   browser's echo cancellation on the track the window is FAST_SUSTAINED_MS:
//   the floor, clamp and text echo guards still stand, and a reply that keeps
//   talking over the user for 300 ms reads as not listening.
// - Given the conversation's shared mic (voice-shared-mic) the monitor taps
//   that graph instead of opening a second capture stream.
// - Talk-over: the echo canceller holds the user's first second down while the
//   reply plays, so the levels above trip late (1.2 s on the voice rig). Where
//   the shared mic's uncancelled capture is trusted (no echo path), ~200 ms of
//   the user talking over the reply SILENCES it at once (muted, not stopped);
//   TALK_CONFIRM_FRAMES more of talking within TALK_OVER_CONFIRM_MS trip the
//   barge-in, and a cough or a door lets the reply be heard again.
// - Over speakers the canceller slips now and then, and half a second of the
//   reply's own sound reads as an interruption. There a trip only SILENCES the
//   reply first: its echo stops with it, a user who is talking goes on and trips
//   the barge-in. A sound that stopped too is handed over as a doubt (`onDoubt`)
//   and the reply is heard again.

import { closeMeterContext, meterContextsClosed } from '@/lib/mic-meter-context'
import { openVoiceMicrophone } from '@/lib/voice-input-device'
import { startVoiceLevelMeter } from '@/lib/voice-level-meter'
import type { MicLevelListener, SharedMic } from '@/lib/voice-shared-mic'
import type { TalkFrame } from '@/lib/voice-talk-over'
import { $voiceSilenceMs } from '@/store/voice-prefs'

const CALIBRATION_MS = 400
const SUSTAINED_MS = 300
const FAST_SUSTAINED_MS = 180
const SUSTAINED_MAJORITY = 0.8
const MIN_TRIGGER_LEVEL = 0.075 // matches the voice loop's silenceLevel
const FLOOR_MULTIPLIER = 3.5
// Playback clamps, scaled from the Python constants (int16 RMS 1500 / 4000
// ≈ byte-domain level 0.14 / 0.37 with the /42 normalization below).
const PLAYBACK_MIN_TRIGGER_LEVEL = 0.14
const TRIGGER_CEILING_LEVEL = 0.37
// Backend default for voice.barge_in_threshold_multiplier
// (speech/voice/mode.DEFAULT_BARGE_MULTIPLIER); the levels above are tuned for it.
export const DEFAULT_BARGE_IN_THRESHOLD_MULTIPLIER = 3
const PLAYBACK_GRACE_MS = 500
const PLAYBACK_GAP_FOR_GRACE_MS = 1_000
const FLOOR_SAMPLE_CAP = 200 // ~3s of quiet-phase levels at rAF cadence
const PRE_ROLL_RESTART_MS = 5_000 // cap pre-roll: restart the recorder while quiet
// The utterance endpoint shares the voice loop's `silenceMs` ($voiceSilenceMs,
// seeded from `voice.silence_duration`) so barge-in capture ends on the same
// silence window the loop uses; read live per frame so a config refresh
// mid-turn keeps the two matched.
const UTTERANCE_MAX_MS = 30_000
// Talk-over frames are ~100 ms: 3 more of talking after the ~200 ms that silenced
// the reply is half a second of speech, longer than a cough.
const TALK_CONFIRM_FRAMES = 3
const TALK_OVER_CONFIRM_MS = 1_500
/** The silenced reply's echo is gone after this (output latency plus the room). */
const ECHO_TAIL_MS = 300
/** Speech heard after that tail which makes a doubted trip a barge-in. */
const DOUBT_SPEECH_MS = 120
/** Quiet that ends a doubted trip, and the longest one can stay undecided. */
const DOUBT_QUIET_MS = 400
const DOUBT_MAX_MS = 1_500
/** The longest sound a doubt can be: longer talk is a barge-in. */
export const DOUBT_SOUND_MS = 800

export interface BargeMonitorCallbacks {
  /** Cut playback / interrupt now; the flag describes capture, not delivery time. */
  onSpeech: (duringPlayback: boolean) => void
  /** Mic levels during a confirmed interruption only, reset to zero when capture ends. */
  onCaptureLevel?: (level: number) => void
  /**
   * The interrupting utterance, complete from its first syllable (pre-roll
   * included), delivered once the user goes quiet. `null` when capture was
   * unavailable — fall back to normal listening.
   */
  onUtterance?: (audio: Blob | null) => void
  /**
   * A short sound over a reply on speakers: its own echo, or one short word
   * ("stop"). The monitor is done; the caller arms a new one and may transcribe
   * it. Omitted: every trip is a barge-in at once.
   */
  onDoubt?: (audio: Blob | null) => void
  /** Such a sound has begun: `onDoubt` or `onSpeech` follows, unless the monitor is stopped. */
  onDoubtOpen?: () => void
  /**
   * Is TTS audio flowing RIGHT NOW? Drives the phase-aware trigger. Omitted
   * (legacy playback-only callers) means "always playing", which preserves
   * the old behavior of a monitor opened at playback start.
   */
  isPlaying?: () => boolean
  /**
   * `voice.barge_in_threshold_multiplier`. Lower = more sensitive. Omitted,
   * null, or non-positive keeps the stock trigger levels.
   */
  thresholdMultiplier?: number | null
  /** The conversation's capture graph: tap it instead of opening the device. */
  mic?: SharedMic | null
  /** Quiet (ms) that ends the captured interruption; read every frame.
   *  Omitted: the voice loop's `$voiceSilenceMs`. */
  silenceMs?: () => number
  /** Mute (true) or unmute the reply without stopping it, while a talk-over
   *  is confirmed. Omitted: talk-over is not read. */
  silencePlayback?: (silenced: boolean) => void
}

export interface BargeTriggerLevels {
  /** Trigger = quiet floor x this (never below MIN_TRIGGER_LEVEL). */
  floorMultiplier: number
  /** Minimum trigger while TTS plays, so speaker bleed alone can't trip. */
  playbackMinTrigger: number
}

/** Trigger levels for a configured `voice.barge_in_threshold_multiplier`,
 *  scaled from the stock levels by its ratio to the backend default. */
export function bargeInTriggerLevels(thresholdMultiplier?: number | null): BargeTriggerLevels {
  const scale =
    typeof thresholdMultiplier === 'number' && Number.isFinite(thresholdMultiplier) && thresholdMultiplier > 0
      ? thresholdMultiplier / DEFAULT_BARGE_IN_THRESHOLD_MULTIPLIER
      : 1

  return { floorMultiplier: FLOOR_MULTIPLIER * scale, playbackMinTrigger: PLAYBACK_MIN_TRIGGER_LEVEL * scale }
}

export function monitorSpeechDuringPlayback(callbacks: BargeMonitorCallbacks): () => void {
  const { floorMultiplier, playbackMinTrigger } = bargeInTriggerLevels(callbacks.thresholdMultiplier)
  const shared = callbacks.mic ?? null
  let disposed = false
  let tripped = false
  let stream: MediaStream | null = null
  let context: AudioContext | null = null
  let stopShared: (() => void) | null = null
  let stopMeter: (() => void) | null = null
  let recorder: MediaRecorder | null = null
  let chunks: Blob[] = []
  let mimeType = ''
  let talkTimer: number | null = null
  // A trip whose sound may be the reply's own echo, since when (audio clock).
  let doubt: null | { at: number; heardAt: number; quietSince: null | number; speechMs: number } = null

  const cleanup = () => {
    if (tripped && !disposed) {
      callbacks.onCaptureLevel?.(0)
    }

    disposed = true

    if (doubt) {
      doubt = null
      callbacks.silencePlayback?.(false)
    }

    if (talkTimer !== null) {
      window.clearTimeout(talkTimer)
      talkTimer = null
      callbacks.silencePlayback?.(false)
    }

    stopMeter?.()
    stopMeter = null

    if (recorder) {
      recorder.ondataavailable = null
      recorder.onstop = null

      if (recorder.state !== 'inactive') {
        try {
          recorder.stop()
        } catch {
          // already stopped
        }
      }
    }

    recorder = null
    chunks = []
    stopShared?.()
    stopShared = null
    closeMeterContext(context)
    context = null

    // The shared stream belongs to the conversation, which releases it.
    if (!shared) {
      stream?.getTracks().forEach(track => track.stop())
    }

    stream = null
  }

  const startSegment = () => {
    if (!stream || typeof MediaRecorder === 'undefined') {
      return
    }

    mimeType =
      ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'].find(type =>
        MediaRecorder.isTypeSupported(type)
      ) ?? ''

    try {
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
    } catch {
      recorder = null

      return
    }

    chunks = []

    recorder.ondataavailable = event => {
      if (event.data.size > 0) {
        chunks.push(event.data)
      }
    }

    recorder.start(250)
  }

  /** Restart the recorder to drop stale pre-roll — only valid while quiet. */
  const rotateSegment = () => {
    if (!recorder || recorder.state === 'inactive') {
      return
    }

    recorder.ondataavailable = null
    recorder.onstop = null

    try {
      recorder.stop()
    } catch {
      // already stopped
    }

    startSegment()
  }

  const finishCapture = (deliver = callbacks.onUtterance) => {
    stopMeter?.()
    stopMeter = null
    const active = recorder
    const type = active?.mimeType || mimeType || 'audio/webm'

    if (!active || active.state === 'inactive') {
      const audio = chunks.length ? new Blob(chunks, { type }) : null

      cleanup()
      deliver?.(audio)

      return
    }

    active.onstop = () => {
      const audio = chunks.length ? new Blob(chunks, { type }) : null

      cleanup()
      deliver?.(audio)
    }

    active.stop()
  }

  // No mediaDevices (an insecure origin): there is no mic to monitor. The conversation's own
  // listening start already reports that, through the recorder's "microphone unsupported" copy.
  if (!shared && !navigator.mediaDevices?.getUserMedia) {
    return cleanup
  }

  const openOwnStream = async () => {
    // Don't open a second capture context while the recorder's is still
    // closing (#75329).
    await meterContextsClosed()

    if (disposed) {
      return null
    }

    const opened = await openVoiceMicrophone({ echoCancellation: true, noiseSuppression: true })

    if (disposed) {
      opened.getTracks().forEach(track => track.stop())

      return null
    }

    return opened
  }

  void (async () => {
    try {
      stream = shared ? shared.stream : await openOwnStream()

      if (!stream || disposed) {
        cleanup()

        return
      }

      startSegment()

      const audioContext = shared ? null : new AudioContext()
      context = audioContext
      const audioNowMs = () => shared?.audioTimeMs() ?? (audioContext?.currentTime ?? 0) * 1_000
      const echoCancelled = shared
        ? shared.echoCancellation
        : stream.getAudioTracks?.()[0]?.getSettings?.().echoCancellation === true
      const sustainedMs = echoCancelled ? FAST_SUSTAINED_MS : SUSTAINED_MS
      const holdMs = callbacks.silenceMs ?? (() => $voiceSilenceMs.get())
      const floorSamples: number[] = []
      const recentAbove: { above: boolean; at: number }[] = []
      let calibratedSince: number | null = null
      let floorLocked = false
      let quietFloor = 0
      let segmentStartedAt = audioNowMs()
      let wasPlaying = false
      let playbackSeen = false
      let lastPlayingAt = 0
      let playbackStoppedAt = -Infinity
      let graceUntil = 0
      let trippedAt = 0
      let quietSince: number | null = null

      const failMeter = () => {
        if (disposed) {
          return
        }

        const undecided = doubt !== null
        cleanup()

        if (undecided) {
          callbacks.onDoubt?.(null)
        } else if (tripped) {
          // Release the conversation's pending capture without transcribing a
          // potentially truncated command. Explicit cancellation stays silent.
          callbacks.onUtterance?.(null)
        }
      }

      const pushFloorSample = (level: number) => {
        floorSamples.push(level)

        if (floorSamples.length > FLOOR_SAMPLE_CAP) {
          floorSamples.shift()
        }

        quietFloor = [...floorSamples].sort((a, b) => a - b)[floorSamples.length >> 1] ?? 0
      }

      const updateTrigger = (level: number, now: number, playing: boolean) => {
        // Playback is observed at delivery, not when a queued audio sample was
        // captured. Historical samples must not backdate playback-onset grace.
        const playbackNow = audioNowMs()

        if (!playing && wasPlaying) {
          playbackStoppedAt = playbackNow
        }

        // Delayed speaker bleed must not become quiet-room speech just because
        // playback stopped before the capture queue drained.
        const capturedDuringPlayback = playing || now <= playbackStoppedAt

        // Calibrate from quiet samples, then hold the floor through playback.
        if (!floorLocked) {
          if (!capturedDuringPlayback) {
            calibratedSince ??= now
            pushFloorSample(level)
          }

          if (capturedDuringPlayback || (calibratedSince !== null && now - calibratedSince >= CALIBRATION_MS)) {
            floorLocked = true
          }
        }

        // Sentence gaps must not chain playback-onset grace windows.
        if (playing && !wasPlaying) {
          if (!playbackSeen || playbackNow - lastPlayingAt >= PLAYBACK_GAP_FOR_GRACE_MS) {
            graceUntil = playbackNow + PLAYBACK_GRACE_MS
          }

          playbackSeen = true
        }

        wasPlaying = playing

        if (playing) {
          lastPlayingAt = playbackNow
        }

        let trigger = Math.max(MIN_TRIGGER_LEVEL, quietFloor * floorMultiplier)

        if (capturedDuringPlayback) {
          trigger = Math.min(Math.max(trigger, playbackMinTrigger), TRIGGER_CEILING_LEVEL)
        }

        // Track ambient drift while quiet and below trigger.
        if (floorLocked && !capturedDuringPlayback && level < trigger) {
          pushFloorSample(level)
        }

        return trigger
      }

      const captureLevel = (level: number, now: number, isCurrent: boolean) => {
        callbacks.onCaptureLevel?.(level)
        // Playback/generation was already cut; silence ends the captured turn.
        if (level >= MIN_TRIGGER_LEVEL) {
          quietSince = null
        } else {
          quietSince ??= now
        }

        if (
          isCurrent &&
          ((quietSince !== null && now - quietSince >= holdMs()) || now - trippedAt >= UTTERANCE_MAX_MS)
        ) {
          finishCapture()
        }
      }

      const trip = (now: number, duringPlayback: boolean) => {
        tripped = true
        trippedAt = now
        quietSince = null

        // The barge-in owns the reply from here (onSpeech stops it).
        if (talkTimer !== null) {
          window.clearTimeout(talkTimer)
          talkTimer = null
        }

        callbacks.onSpeech(duringPlayback)
        // onSpeech stopped the reply: whatever plays next is heard.
        callbacks.silencePlayback?.(false)

        if (disposed) {
          return
        }

        if (!callbacks.onUtterance || !recorder) {
          cleanup()
          callbacks.onUtterance?.(null)
        }
      }

      let talkFrames = 0
      // Until the shared mic's uncancelled capture shows there is no echo path (it may have none).
      let echoPossible = true

      const settleDoubt = (open: NonNullable<typeof doubt>, level: number, now: number, isCurrent: boolean) => {
        if (level < MIN_TRIGGER_LEVEL) {
          open.quietSince ??= now
        } else {
          open.quietSince = null
          open.speechMs += now - open.at > ECHO_TAIL_MS ? now - open.heardAt : 0
        }

        open.heardAt = now

        if (open.speechMs >= DOUBT_SPEECH_MS) {
          doubt = null
          trip(now, true)
        } else if (
          isCurrent &&
          ((open.quietSince !== null && now - open.quietSince >= DOUBT_QUIET_MS) || now - open.at >= DOUBT_MAX_MS)
        ) {
          doubt = null
          callbacks.silencePlayback?.(false)
          finishCapture(callbacks.onDoubt)
        }
      }

      const doubtOrTrip = (now: number, playing: boolean) => {
        if (playing && echoPossible && callbacks.onDoubt && callbacks.silencePlayback) {
          doubt = { at: now, heardAt: now, quietSince: null, speechMs: 0 }
          callbacks.silencePlayback(true)
          callbacks.onDoubtOpen?.()
        } else {
          trip(now, playing || now <= playbackStoppedAt)
        }
      }

      const onTalk = (talk: TalkFrame) => {
        const silencePlayback = callbacks.silencePlayback
        echoPossible = !talk.uncancelled

        if (disposed || tripped || doubt || !silencePlayback) {
          return
        }

        if (talkTimer === null) {
          if (talk.talkOver) {
            silencePlayback(true)
            talkFrames = 0
            talkTimer = window.setTimeout(() => {
              talkTimer = null
              silencePlayback(false)
            }, TALK_OVER_CONFIRM_MS)
          }

          return
        }

        talkFrames += talk.talking ? 1 : 0

        if (talkFrames >= TALK_CONFIRM_FRAMES) {
          trip(audioNowMs(), true)
        }
      }

      const onLevel = (level: number, now: number, isCurrent: boolean) => {
        if (disposed) {
          return
        }

        if (tripped) {
          captureLevel(level, now, isCurrent)

          return
        }

        if (doubt) {
          settleDoubt(doubt, level, now, isCurrent)

          return
        }

        const playing = callbacks.isPlaying ? callbacks.isPlaying() : true
        const trigger = updateTrigger(level, now, playing)
        const above = floorLocked && level >= trigger && now >= graceUntil
        recentAbove.push({ above, at: now })

        while (recentAbove.length && now - recentAbove[0].at > sustainedMs) {
          recentAbove.shift()
        }

        const aboveCount = recentAbove.reduce((count, sample) => count + (sample.above ? 1 : 0), 0)
        const spanMs = recentAbove.length ? now - recentAbove[0].at : 0

        if (
          above &&
          spanMs >= sustainedMs * SUSTAINED_MAJORITY &&
          aboveCount >= recentAbove.length * SUSTAINED_MAJORITY
        ) {
          doubtOrTrip(now, playing)
        } else if (isCurrent && !above && now - segmentStartedAt >= PRE_ROLL_RESTART_MS) {
          // Bound quiet pre-roll only after queued speech has been considered.
          rotateSegment()
          segmentStartedAt = now
        }
      }

      if (shared) {
        const offLevel = shared.onLevel(onLevel as MicLevelListener)
        const offFailure = shared.onFailure(failMeter)
        const offTalk = shared.onTalk(onTalk)

        // Words already being captured end with the old microphone; otherwise record the new one.
        const offSwitch = shared.onSwitch(() => {
          stream = shared.stream

          if (tripped || doubt) {
            return
          }

          // What the old microphone taught does not hold for this one. Mid-reply nothing can be learned
          // (the reply would count as quiet): judge as when armed mid-reply, by the playback minimum
          // after the grace, and take the sound for echo until this one shows otherwise.
          floorSamples.length = recentAbove.length = quietFloor = 0
          calibratedSince = null
          floorLocked = false
          echoPossible = true
          graceUntil = wasPlaying ? audioNowMs() + PLAYBACK_GRACE_MS : graceUntil

          if (recorder?.state === 'recording') {
            rotateSegment()
          } else {
            startSegment()
          }
        })

        stopMeter = offLevel
        stopShared = () => {
          offLevel()
          offFailure()
          offTalk()
          offSwitch()
        }

        if (shared.failed) {
          failMeter()
        }
      } else if (audioContext) {
        const source = audioContext.createMediaStreamSource(stream)
        stopMeter = startVoiceLevelMeter(audioContext, source, onLevel, failMeter).stop
      }
    } catch {
      cleanup()
    }
  })()

  return cleanup
}
