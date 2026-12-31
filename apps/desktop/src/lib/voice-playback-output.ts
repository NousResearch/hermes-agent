/**
 * The audio OUTPUT layer of read-aloud: every AudioContext and HTMLAudioElement a clip plays
 * through is opened here, so ONE Pause reaches every player (streaming socket, progressive
 * prefetch, data-URL, client-direct).
 *
 * Pause suspends every live context, pauses every live element, defers element starts and
 * stall-guard timers, and holds new clips (`whilePlaybackPaused`). Resume undoes all of it. A
 * user Stop clears the pause (`clearPlaybackPause`); the internal pre-start stops do not.
 */
import { hostHas } from '@/lib/host-capabilities'
import { fadeGain, openPcmContext, pcm16ToFloat32, PcmPlayer, type PlayedChunk } from '@/lib/pcm-player'
import { sharedSpeechContext } from '@/lib/voice-sound-gate'
import { $readAloudVolume } from '@/store/read-aloud-volume'
import { $voicePlaybackPaused } from '@/store/voice-playback'

const contexts = new Set<AudioContext>()
/** Each context's analyser (sources -> analyser -> volume -> destination): the banner waveform
 *  reads it, ahead of the volume so a quiet setting still draws the speech. */
const analysers = new WeakMap<AudioContext, AnalyserNode>()
/** Each context's volume stage. */
const gains = new WeakMap<AudioContext, GainNode>()
/** Elements that are live, and whether they were asked to play while paused. */
const elements = new Map<HTMLAudioElement, { wantsPlay: boolean }>()
/** Timers that fired while paused: re-armed with their original delay on resume. */
const deferredTimers = new Set<{ fire: () => void; ms: number; cancelled: boolean }>()

export const isPlaybackPaused = (): boolean => $voicePlaybackPaused.get()

/** Muted while the user talks over a reply (`silenceVoicePlayback`): the audio keeps running. */
let muted = false

const outputLevel = (): number => (muted ? 0 : $readAloudVolume.get())

/** Mute or unmute everything playing, and everything that starts until it is unmuted. */
export function setPlaybackMuted(next: boolean): void {
  muted = next
  applyOutputLevel()
}

function applyOutputLevel(): void {
  for (const context of contexts) {
    const gain = gains.get(context)

    if (gain) {
      fadeGain(context, gain, outputLevel())
    }
  }

  for (const element of elements.keys()) {
    element.volume = $readAloudVolume.get()
    element.muted = muted
  }
}

/** Put `context` under this layer (pause, volume, mute, waveform). Safe to repeat. */
function adoptContext(context: AudioContext): void {
  for (const known of contexts) {
    if (known.state === 'closed') {
      contexts.delete(known)
    }
  }

  if (contexts.has(context)) {
    // The Webapp's shared context is resumed by whoever asks for it: a pause still holds it.
    if (isPlaybackPaused()) {
      void context.suspend?.().catch(() => undefined)
    }

    return
  }

  contexts.add(context)

  // Web Audio clips have no <audio> element for the waveform to tap: route them through an
  // analyser, ahead of the volume so a quiet setting still draws the speech.
  const gain = context.createGain?.()
  const output: AudioNode = gain ?? context.destination

  if (gain) {
    gain.gain.value = outputLevel()
    gain.connect(context.destination)
    gains.set(context, gain)
  }

  const analyser = context.createAnalyser?.()

  if (analyser) {
    analyser.fftSize = 512
    analyser.smoothingTimeConstant = 0.65
    analyser.connect(output)
    analysers.set(context, analyser)
  }

  if (isPlaybackPaused()) {
    void context.suspend?.().catch(() => undefined)
  }
}

/** A context for one PCM clip or stream, at its own rate. Suspended at once while paused; null when Web Audio
 *  is absent. */
export function openPlaybackContext(sampleRate: number): AudioContext | null {
  if (typeof AudioContext === 'undefined') {
    return null
  }

  // A browser lets only the context a tap unlocked be heard, so there every clip shares that one.
  const context = hostHas('gestureGatedSound') ? sharedSpeechContext() : openPcmContext(sampleRate)
  adoptContext(context)

  if (!isPlaybackPaused() && context.state === 'suspended') {
    // Autoplay policy can hand back a suspended context without a user gesture (a wake-word turn).
    void context.resume().catch(() => undefined)
  }

  return context
}

/** Where a clip's sources connect in `context`, including one another module opened. */
export function playbackInput(context: AudioContext): AudioNode {
  adoptContext(context)

  return analysers.get(context) ?? gains.get(context) ?? context.destination
}

// A volume change reaches the clip playing now, not only the next one.
$readAloudVolume.listen(applyOutputLevel)

/** The analyser of the newest live context, for the waveform of a Web Audio clip; null when none. */
export function activePlaybackAnalyser(): AnalyserNode | null {
  let newest: AudioContext | null = null

  for (const context of contexts) {
    newest = context.state === 'closed' ? newest : context
  }

  return newest ? (analysers.get(newest) ?? null) : null
}

/** Close a clip's own context. The Webapp's shared one lives on for the next clip. */
export function closePlaybackContext(context: AudioContext): void {
  if (hostHas('gestureGatedSound')) {
    return
  }

  contexts.delete(context)
  void context.close().catch(() => undefined)
}

/**
 * Start an element through the output layer. While paused the start is deferred to Resume.
 * The returned promise rejects like `play()` does; a stub `play()` returning undefined (jsdom)
 * is tolerated.
 */
export function playElement(element: HTMLAudioElement): Promise<void> {
  element.volume = $readAloudVolume.get()
  element.muted = muted

  if (isPlaybackPaused()) {
    elements.set(element, { wantsPlay: true })

    return Promise.resolve()
  }

  elements.set(element, { wantsPlay: false })

  return Promise.resolve(element.play())
}

export function releaseElement(element: HTMLAudioElement | null): void {
  if (element) {
    elements.delete(element)
  }
}

/** `setTimeout` for stall guards: a timer that comes due while paused fires only after Resume,
 *  re-armed with its full delay (the audio it guards did not advance while paused). */
export function pausableTimeout(fire: () => void, ms: number): () => void {
  const timer = { cancelled: false, fire, ms }
  let handle: null | number = null

  const arm = () => {
    handle = window.setTimeout(() => {
      handle = null

      if (timer.cancelled) {
        return
      }

      if (isPlaybackPaused()) {
        deferredTimers.add(timer)
        timer.fire = () => arm()

        return
      }

      fire()
    }, ms)
  }

  arm()

  return () => {
    timer.cancelled = true
    deferredTimers.delete(timer)

    if (handle !== null) {
      window.clearTimeout(handle)
      handle = null
    }
  }
}

/** Resolves once playback is not paused, or with false when `stopped()` turns true meanwhile. */
export async function whilePlaybackPaused(stopped: () => boolean, pollMs = 200): Promise<boolean> {
  while (isPlaybackPaused()) {
    if (stopped()) {
      return false
    }

    await new Promise(resolve => setTimeout(resolve, pollMs))
  }

  return !stopped()
}

export function pauseVoicePlayback(): void {
  if (isPlaybackPaused()) {
    return
  }

  $voicePlaybackPaused.set(true)

  for (const context of contexts) {
    void context.suspend?.().catch(() => undefined)
  }

  for (const [element, state] of elements) {
    if (!element.paused) {
      state.wantsPlay = true
      element.pause()
    }
  }
}

export function resumeVoicePlayback(): void {
  if (!isPlaybackPaused()) {
    return
  }

  $voicePlaybackPaused.set(false)

  for (const context of contexts) {
    void context.resume().catch(() => undefined)
  }

  for (const [element, state] of elements) {
    if (state.wantsPlay) {
      state.wantsPlay = false
      void Promise.resolve(element.play()).catch(() => undefined)
    }
  }

  for (const timer of [...deferredTimers]) {
    deferredTimers.delete(timer)

    if (!timer.cancelled) {
      timer.fire()
    }
  }
}

/** A user Stop ends the pause with everything it held (the players close their own outputs). */
export function clearPlaybackPause(): void {
  deferredTimers.clear()
  $voicePlaybackPaused.set(false)
}

/**
 * One clip's raw int16 mono PCM, arriving in arbitrary (not sample-aligned) chunks, played as one continuous
 * sound (`PcmPlayer`). Shared by the streaming socket and the progressive prefetch player.
 */
export interface PcmScheduler {
  /** Something is playing, or scheduled to. */
  readonly active: boolean
  /** Schedule the whole samples in `bytes` (an odd trailing byte carries to the next push).
   *  Null when there was nothing to play yet. */
  push(bytes: Uint8Array): null | PlayedChunk
  /** Milliseconds of scheduled audio still ahead of the context clock. */
  remainingMs(): number
  /** Fade out whatever is scheduled and close the context, unless it is the Webapp's shared one. */
  close(): void
}

export function createPcmScheduler(context: AudioContext, rate: number, onDrained?: () => void): PcmScheduler {
  const player = new PcmPlayer(context, playbackInput(context), onDrained)
  let carry = new Uint8Array(0)

  return {
    get active() {
      return player.active
    },
    push(bytes) {
      const joined = new Uint8Array(carry.length + bytes.length)
      joined.set(carry)
      joined.set(bytes, carry.length)

      const usable = joined.length - (joined.length % 2)
      carry = joined.slice(usable)

      return player.play(pcm16ToFloat32(joined.subarray(0, usable)), rate)
    },
    remainingMs() {
      return Math.max(0, player.end - context.currentTime) * 1_000
    },
    close() {
      if (hostHas('gestureGatedSound')) {
        player.release()

        return
      }

      contexts.delete(context)
      player.close()
    }
  }
}
