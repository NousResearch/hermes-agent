import { resolveGatewayWsUrl } from '@hermes/shared'

import { openGatewaySocket } from '@/api/canonical-protocol'
import type { OwnerScope } from '@/api/client'
import { getApiRequestConnection, getApiRequestProfile, speakText } from '@/hermes'
import { hostHas } from '@/lib/host-capabilities'
import { openPcmContext, type PcmPlayer } from '@/lib/pcm-player'
import { endAudibleSpeech, markSpeechAudible } from '@/lib/voice-audible-speech'
import { directTtsConfig, type DirectTtsConfig } from '@/lib/voice-client-direct'
import { openClientDirectSpeechSession } from '@/lib/voice-direct-speech'
import { sharedSpeechContext, soundAllowed, soundUnlocked, speechElement, waitForSound } from '@/lib/voice-sound-gate'
import { clearVoiceSpeechFailure, reportVoiceSpeechFailure } from '@/lib/voice-speech-failure'
import { localTicketWaitMs, RECONNECT_ATTEMPT_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'
import {
  $voicePlayback,
  setVoicePlaybackState,
  type VoicePlaybackSource,
  type VoicePlaybackState
} from '@/store/voice-playback'

import { sanitizeTextForSpeech } from './speech-text'
import {
  clearPlaybackPause,
  closePlaybackContext,
  createPcmScheduler,
  openPlaybackContext,
  pausableTimeout,
  type PcmScheduler,
  playbackInput,
  playElement,
  releaseElement,
  setPlaybackMuted,
  whilePlaybackPaused
} from './voice-playback-output'
import { audioHash, audioTrace, describeUtterance } from './voice-playback-trace'

// [AUTO-SPEAK-DBG] AUDIO-LAYER identity. `playbackEpoch` is bumped once per
// barge/stop, so an audio uid that repeats means the SAME element or PCM buffer
// was started again, and two uids sharing a payload `hash` mean the same BYTES
// were played twice — the "this exact audio played twice" evidence the text
// layer cannot produce.
let playbackEpoch = 0
let playRequestSeq = 0

function bumpEpoch(reason: string): number {
  playbackEpoch += 1
  audioTrace('epoch', `id=${playbackEpoch} reason=${reason}`)

  return playbackEpoch
}

function attemptOf(options: VoicePlaybackOptions): number {
  return options.attempt ?? 0
}

// Free Edge TTS occasionally hands back audio that never fires `playing`/`ended`
// nor `error` — leaving voice mode stuck "speaking" forever. Reject if playback
// fails to start or stalls mid-stream for this long (rearmed on each progress
// tick, so legitimately long speech is never cut off).
const PLAYBACK_STALL_MS = 15_000

let currentAudio: HTMLAudioElement | null = null
// Every live playback registers its barge-in stop here: streaming sessions
// (kill the WebSocket + AudioContext) and data-URL audio elements (cut
// playback). A single slot cannot represent two overlapping playbacks — the
// overwritten session keeps its socket open, keeps scheduling buffers, and
// its audio resurfaces on a later turn (#91991). Draining the whole set keeps
// stopVoicePlayback() deterministic no matter how playbacks overlap.
const liveStops = new Set<() => void>()
const liveDismissals = new Set<() => void>()
let sequence = 0
// Talk-over silence (voice-barge-in): the mic heard the user over the reply before the barge-in
// confirmed. Every live output mutes at once, and one that starts meanwhile (the next sentence)
// starts muted; the monitor that set it clears it (a cough, the barge-in, its teardown).
let silenced = false
// When each playback context's last scheduled speech ends (its own clock, seconds). The playback
// status stays 'speaking' for a whole session, through a tool run's silence; this is when audio
// actually comes out of the speakers.
const soundingUntil = new Map<AudioContext, number>()

// The speaker. This module owns ONE audio slot, and a delivery start that reached into it would cut
// the clip already speaking, so delivery starts QUEUE behind the current holder instead. A user Stop
// cancels everything still waiting.
let speakerHolder: null | symbol = null
let deliverySpeakerEpoch = 0
const deliveryWaiters: Array<{ epoch: number; resolve: (holder: null | symbol) => void }> = []

/** Take the speaker now, or wait for whoever holds it. Null = a Stop cancelled us. */
function acquireDeliverySpeaker(): Promise<null | symbol> {
  if (!speakerHolder) {
    return Promise.resolve(takeSpeaker())
  }

  const epoch = deliverySpeakerEpoch

  return new Promise(resolve => {
    deliveryWaiters.push({ epoch, resolve })
  })
}

/** Hold the speaker, displacing any earlier holder (whose late release then does nothing). */
function takeSpeaker(): symbol {
  speakerHolder = Symbol('speaker')

  return speakerHolder
}

/** Hand the speaker to the next still-current waiter. Only its holder can release it. */
function releaseSpeaker(holder: symbol): void {
  if (speakerHolder !== holder) {
    return
  }

  speakerHolder = null

  while (deliveryWaiters.length > 0) {
    const next = deliveryWaiters.shift()!

    if (next.epoch === deliverySpeakerEpoch) {
      next.resolve(takeSpeaker())

      return
    }

    // Cancelled by a Stop while it waited: it never acquired the speaker.
    next.resolve(null)
  }
}

/** A user Stop: nothing still queued behind the clip may start. */
function cancelDeliveryWaiters(): void {
  deliverySpeakerEpoch += 1

  const pending = deliveryWaiters.splice(0)
  pending.forEach(waiter => waiter.resolve(null))
}

// ---------------------------------------------------------------------------
// PREFETCH LANE — synthesize the NEXT span while the current one plays, so the gap between clips is
// not a synthesis round-trip.
//
// A prefetch must not disturb the clip that is speaking, and must not outlive a Stop:
//   * it opens its own WebSocket and buffers raw PCM, with no AudioContext;
//   * it never touches `liveStops`, `currentAudio`, `sequence` or the speaker lock;
//   * `stopVoicePlayback()` discards it and closes its socket;
//   * it commits nothing. Playback still goes through the speaker slot (`playPrefetchedBuffer`), so a
//     discarded prefetch is never heard and never counted as heard.
// ---------------------------------------------------------------------------

/** Bound the lane's memory: at most this many buffered spans retained at once. */
const PREFETCH_MAX_ENTRIES = 2

interface PrefetchEntry {
  key: string
  /** The SANITIZED text this buffer was synthesized from — playback must match it. */
  text: string
  epoch: number
  rate: number
  chunks: Uint8Array[]
  bytes: number
  /** A clip synthesized over REST instead (no speak-stream socket): played as a data URL. */
  dataUrl: null | string
  ready: boolean
  failed: boolean
  disposed: boolean
  ws: WebSocket | null
  /** Resolves once the entry is ready, failed or disposed — what a waiting span awaits. */
  settled: Promise<void>
  settle: () => void
  /** Set by a player that adopted this entry while it streams: called on every PCM chunk and once
   *  more when the entry settles (ready, failed or disposed). */
  onData: null | (() => void)
}

const prefetchLane = new Map<string, PrefetchEntry>()

function disposePrefetch(entry: PrefetchEntry): void {
  entry.disposed = true
  entry.settle()

  try {
    entry.ws?.close()
  } catch {
    // already closed
  }

  entry.ws = null
  entry.chunks = []
  entry.bytes = 0
  entry.dataUrl = null
}

function evictPrefetches(): void {
  while (prefetchLane.size > PREFETCH_MAX_ENTRIES) {
    const oldest = prefetchLane.keys().next().value as string | undefined

    if (oldest === undefined) {
      return
    }

    const entry = prefetchLane.get(oldest)

    if (entry) {
      disposePrefetch(entry)
    }

    prefetchLane.delete(oldest)
  }
}

/**
 * Begin synthesizing `text` on its OWN socket, buffering raw int16 PCM and playing NOTHING.
 * Best-effort: any failure leaves the lane empty and the span plays through the normal
 * ladder — a prefetch is an optimisation, never a correctness dependency.
 */
export function prefetchSpeechSpan(text: string, options: VoicePlaybackOptions): void {
  const key = options.prefetchKey

  if (!key || options.syncOnly) {
    return
  }

  // Nothing can sound before the browser's tap, and a reply dropped until then is never synthesized.
  if (!soundUnlocked()) {
    return
  }

  const existing = prefetchLane.get(key)

  if (existing && !existing.failed && !existing.disposed) {
    return
  }

  const speakable = sanitizeTextForSpeech(text)

  if (!speakable) {
    return
  }

  let settle!: () => void

  const settled = new Promise<void>(resolve => {
    settle = resolve
  })

  const entry: PrefetchEntry = {
    bytes: 0,
    chunks: [],
    dataUrl: null,
    disposed: false,
    epoch: bumpEpoch('prefetchSpeechSpan'),
    failed: false,
    key,
    rate: 24_000,
    ready: false,
    settle: () => {
      settle()
      entry.onData?.()
    },
    onData: null,
    settled,
    text: speakable,
    ws: null
  }

  prefetchLane.set(key, entry)
  evictPrefetches()

  void (async () => {
    const wsUrl = await resolveSpeakStreamUrl(options).catch(() => null)

    if (entry.disposed) {
      return
    }

    // No usable speak-stream socket, or it was refused or failed: synthesize the clip over the REST speak
    // call while the previous clip plays, so the next one does not wait for it.
    let viaRestStarted = false

    const viaRest = async () => {
      if (viaRestStarted || entry.ready || entry.disposed) {
        return
      }

      viaRestStarted = true
      entry.ws = null

      try {
        entry.dataUrl = (await speakText(speakable, options)).data_url || null
      } catch {
        entry.dataUrl = null
      }

      entry.ready = Boolean(entry.dataUrl) && !entry.disposed
      entry.failed = !entry.ready
      entry.settle()
      audioTrace(entry.ready ? 'prefetch:ready' : 'prefetch:fallback', `key=${key} epoch=${entry.epoch} kind=data-url`)
    }

    if (!wsUrl) {
      await viaRest()

      return
    }

    const utter = describeUtterance(options)

    audioTrace('prefetch:open', `key=${key} epoch=${entry.epoch} utter=${utter} attempt=${attemptOf(options)}`)

    try {
      const ws = openGatewaySocket(wsUrl)
      ws.binaryType = 'arraybuffer'
      entry.ws = ws

      const pending: string[] = []

      const send = (frame: object) => {
        const data = JSON.stringify(frame)

        if (ws.readyState === WebSocket.OPEN) {
          ws.send(data)
        } else if (ws.readyState === WebSocket.CONNECTING) {
          pending.push(data)
        }
      }

      ws.onopen = () => {
        pending.splice(0).forEach(data => ws.send(data))
      }

      ws.onmessage = event => {
        if (entry.disposed) {
          return
        }

        if (typeof event.data !== 'string') {
          // COPY: the ArrayBuffer is not ours to retain.
          const copy = new Uint8Array(event.data as ArrayBuffer)
          entry.chunks.push(copy)
          entry.bytes += copy.length
          entry.onData?.()

          return
        }

        let frame: { sample_rate?: number; type?: string }

        try {
          frame = JSON.parse(event.data) as typeof frame
        } catch {
          return
        }

        if (frame.type === 'start') {
          entry.rate = frame.sample_rate || 24_000
        } else if (frame.type === 'end') {
          entry.ready = true
          entry.settle()
          audioTrace('prefetch:ready', `key=${key} epoch=${entry.epoch} bytes=${entry.bytes} rate=${entry.rate} utter=${utter}`)
        } else if (frame.type === 'fallback') {
          audioTrace('prefetch:fallback', `key=${key} epoch=${entry.epoch} utter=${utter}`)
          void viaRest()
        }
      }

      ws.onerror = () => {
        void viaRest()
      }

      ws.onclose = () => {
        void viaRest()
      }

      send({ text: speakable })
      send({ done: true })
    } catch {
      void viaRest()
    }
  })()
}

/**
 * Drop one turn's prefetched audio and close its sockets. Called by the delivery core on
 * halt AND by the prefetch sink's `discardPrefetched`: a discarded prefetch must never be
 * played, and therefore never committed as PLAYED.
 */
export function discardSpeechPrefetch(turnId: string): void {
  const prefix = `${turnId}:`

  for (const [key, entry] of prefetchLane) {
    if (key.startsWith(prefix)) {
      disposePrefetch(entry)
      prefetchLane.delete(key)
    }
  }
}

/** The same turn now speaks under `toTurnId`: its warmed clips follow it (keys are `<turnId>:<seq>`). */
export function rekeySpeechPrefetch(fromTurnId: string, toTurnId: string): void {
  const prefix = `${fromTurnId}:`

  for (const [key, entry] of [...prefetchLane]) {
    if (key.startsWith(prefix)) {
      const moved = `${toTurnId}:${key.slice(prefix.length)}`

      prefetchLane.delete(key)
      entry.key = moved
      prefetchLane.set(moved, entry)
    }
  }
}

/** ONE Stop halts EVERYTHING, prefetch included — no silent socket may survive it. */
function discardAllPrefetches(): void {
  for (const entry of prefetchLane.values()) {
    disposePrefetch(entry)
  }

  prefetchLane.clear()
}

/** How long a span waits for its own in-flight prefetch before synthesizing afresh. Waiting
 *  is never slower than starting over (the prefetch already paid part of the round-trip) and
 *  it keeps a second synthesis off the provider; the bound only guards a stuck socket. */
const PREFETCH_WAIT_MS = PLAYBACK_STALL_MS

/** How long past its scheduled end a fully scheduled prefetched clip may run before it is ended
 *  on the audio clock (see armDrain in playPrefetchedBuffer). */
const DRAIN_GRACE_MS = 250

/** The player fades out just after its last chunk: closing the context at once would cut that fade short. */
const FADE_TAIL_MS = 20

/**
 * Take the buffered span for `options.prefetchKey`, or null. An entry still synthesizing is
 * AWAITED (bounded by PREFETCH_WAIT_MS; a Stop disposes it and ends the wait). A failed,
 * disposed, timed-out or text-mismatched entry is disposed and never played (late audio must
 * never be used, and a buffer synthesized for different text must never be substituted).
 */
async function consumePrefetch(options: VoicePlaybackOptions, speakable: string): Promise<PrefetchEntry | null> {
  const key = options.prefetchKey

  if (!key) {
    return null
  }

  const entry = prefetchLane.get(key)

  if (!entry) {
    return null
  }

  // Still streaming over its socket: hand it over now and play its PCM as it arrives, rather than
  // hold a clip whose first sentence is ready.
  if (!entry.ready && !entry.failed && !entry.disposed && entry.ws && entry.text === speakable) {
    prefetchLane.delete(key)
    audioTrace('prefetch:adopt', `key=${key} epoch=${entry.epoch} bytes=${entry.bytes}`)

    return entry
  }

  if (!entry.ready && !entry.failed && !entry.disposed && entry.text === speakable) {
    // Left in the lane while we wait, so a Stop still reaches (and disposes) it.
    audioTrace('prefetch:await', `key=${key} epoch=${entry.epoch}`)

    let timer: null | number = null

    await Promise.race([
      entry.settled,
      new Promise<void>(resolve => {
        timer = window.setTimeout(resolve, PREFETCH_WAIT_MS)
      })
    ])

    if (timer !== null) {
      window.clearTimeout(timer)
    }
  }

  if (prefetchLane.get(key) === entry) {
    prefetchLane.delete(key)
  }

  if (entry.disposed || entry.failed || !entry.ready || entry.text !== speakable) {
    disposePrefetch(entry)

    return null
  }

  return entry
}

/**
 * Play a buffered span through the SAME speaker slot: it registers in `liveStops`, so ONE Stop
 * cancels it exactly like any other clip, and it reports audio truth the same way —
 * 'done' once audio was emitted, 'interrupted' if it was cancelled before it started.
 * 'fallback' means the buffer was unusable and the caller must run the normal ladder.
 */
function playPrefetchedBuffer(
  entry: PrefetchEntry,
  options: VoicePlaybackOptions,
  isCurrent: () => boolean
): Promise<'done' | 'fallback' | 'interrupted'> {
  const utter = describeUtterance(options)

  if (entry.ready && entry.bytes < 2) {
    disposePrefetch(entry)

    return Promise.resolve('fallback')
  }

  // PROGRESSIVE: an entry may still be streaming (consumePrefetch adopts it). Each
  // chunk is scheduled the moment it arrives, so the clip starts on its first sentence instead of
  // after its last. A READY entry is the same path with nothing left to wait for.
  let context: AudioContext | null = null
  let scheduler: null | PcmScheduler = null
  let cancelGuard: (() => void) | null = null
  let cancelDrain: (() => void) | null = null
  let endAudible = (): void => undefined
  let started = false
  let settled = false
  let consumed = 0 // bytes of entry.chunks already scheduled
  const uid = `pf#${entry.epoch}.0@${attemptOf(options)}`

  let stop: () => void = () => undefined
  let settle: (value: 'done' | 'fallback' | 'interrupted') => void = () => undefined

  const done = new Promise<'done' | 'fallback' | 'interrupted'>(resolve => {
    settle = value => {
      if (settled) {
        return
      }

      settled = true
      liveStops.delete(stop)
      entry.onData = null
      cancelGuard?.()
      cancelDrain?.()

      audioTrace('session:settle', `epoch=${entry.epoch} kind=prefetch value=${value} started=${started} utter=${utter}`)

      endAudible()
      endPlaybackContext(context, scheduler)
      context = null
      // A clip cut before its end must not keep synthesizing (or keep its socket open).
      disposePrefetch(entry)
      resolve(value)
    }
  })

  // THE SAME barge-in registry: one Stop reaches this clip exactly like any other.
  stop = () => settle(started ? 'done' : 'interrupted')
  liveStops.add(stop)

  // No new audio and nothing left to play for this long: a dead socket or a context that never
  // resumes would otherwise hold the speaker forever. Deferred while paused.
  const playbackClock = () =>
    `active=${Boolean(scheduler?.active)} ready=${entry.ready} state=${context?.state ?? 'none'} ` +
    `t=${context ? context.currentTime.toFixed(2) : '-'} left=${Math.round(scheduler?.remainingMs() ?? 0)}ms`

  const armStall = () => {
    cancelGuard?.()
    cancelGuard = pausableTimeout(
      () => {
        audioTrace('prefetch:stall', `uid=${uid} ${playbackClock()} utter=${utter}`)
        settle(started ? 'done' : 'fallback')
      },
      Math.ceil(scheduler?.remainingMs() ?? 0) + PLAYBACK_STALL_MS
    )
  }

  // The last source's `ended` can be missed, which would hold the speaker until the stall watchdog. Once the
  // whole clip is scheduled, end it on the audio clock like the stream path (finishWhenDrained) and let
  // the player's drain only end it sooner. A clock still running re-arms; a stuck one is left to the watchdog.
  const armDrain = (delayMs: number) => {
    cancelDrain?.()
    cancelDrain = pausableTimeout(() => {
      const left = scheduler?.remainingMs() ?? 0

      if (left > DRAIN_GRACE_MS) {
        armDrain(left + DRAIN_GRACE_MS)

        return
      }

      if (scheduler?.active) {
        audioTrace('prefetch:drain', `uid=${uid} ended missed ${playbackClock()} utter=${utter}`)
      }

      settle(started ? 'done' : 'fallback')
    }, delayMs)
  }

  const finishIfDrained = () => {
    if (!settled && !scheduler?.active && (entry.ready || entry.failed || entry.disposed)) {
      if (entry.failed && started) {
        audioTrace('prefetch:truncated', `key=${entry.key} epoch=${entry.epoch} utter=${utter}`)
      }

      settle(started ? 'done' : 'fallback')
    }
  }

  const schedule = () => {
    if (settled) {
      return
    }

    try {
      let offset = 0

      for (const chunk of entry.chunks) {
        const end = offset + chunk.length

        if (end > consumed) {
          context ??= openPlaybackContext(entry.rate)

          if (!context) {
            settle('fallback')

            return
          }

          scheduler ??= createPcmScheduler(context, entry.rate, () => window.setTimeout(finishIfDrained, FADE_TAIL_MS))

          if (scheduler.push(chunk.subarray(Math.max(0, consumed - offset)))) {
            if (!started) {
              started = true
              audioTrace('audio:play', `uid=${uid} kind=prefetch ready=${entry.ready} utter=${utter}`)
              audioTrace('prefetch:use', `key=${entry.key} epoch=${entry.epoch} bytes=${entry.bytes} ready=${entry.ready} utter=${utter}`)

              if (isCurrent()) {
                setVoicePlaybackState(currentState('speaking', options))
              }

              endAudible = markSpeechAudible(entry.text)
              firstAudible(options)
            }
          }
        }

        offset = end
      }

      consumed = offset
      armStall()

      if (context && scheduler) {
        markSounding(context, context.currentTime + scheduler.remainingMs() / 1_000)
      }

      if (started && (entry.ready || entry.failed || entry.disposed)) {
        armDrain(Math.ceil(scheduler?.remainingMs() ?? 0) + DRAIN_GRACE_MS)
      }

      finishIfDrained()
    } catch {
      settle(started ? 'done' : 'fallback')
    }
  }

  entry.onData = schedule
  schedule()

  return done
}

// A shared, lazily-created AudioContext used only to nudge the browser's
// autoplay state out of "suspended". A wake-word-started voice turn has no
// preceding user gesture, so the first HTMLAudioElement.play() can be rejected
// with NotAllowedError. resume()-ing a context is the documented way to recover
// once the app is allowed to make sound; on Electron chat windows the
// no-user-gesture-required policy means this is already unlocked, so this is a
// cheap no-op fallback for other surfaces.
let unlockCtx: AudioContext | null = null

async function unlockAutoplay(): Promise<void> {
  if (typeof window === 'undefined') {
    return
  }

  const Ctor =
    window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext

  if (!Ctor) {
    return
  }

  if (!unlockCtx) {
    unlockCtx = new Ctor()
  }

  if (unlockCtx.state === 'suspended') {
    await unlockCtx.resume()
  }
}

function currentState(
  status: VoicePlaybackState['status'],
  options?: VoicePlaybackOptions,
  audioElement: HTMLAudioElement | null = null
): VoicePlaybackState {
  return {
    audioElement,
    messageId: options?.messageId ?? null,
    sequence,
    source: options?.source ?? null,
    status
  }
}

/** The speaking session's owner: a Bot chat synthesizes with its own
 *  profile's TTS voice, minted against the Bot's own connection. Omitted
 *  halves → the active (connection, profile). */
export interface VoicePlaybackOptions extends OwnerScope {
  messageId?: string | null
  /** Skip the client-direct/stream rungs and POST straight to /api/audio/speak.
   *  For callers whose stream path (client-direct, else WS relay) already
   *  answered `fallback` this reply; the relay may not have been probed. */
  syncOnly?: boolean
  source: VoicePlaybackSource
  /** A read-aloud delivery clip: it waits for the speaker instead of cutting off what is playing. */
  queued?: boolean
  /** PREFETCH LANE: the (turn, span) key whose buffered audio this start should consume. */
  prefetchKey?: string
  /** Trace only: the caller's retry attempt ordinal. */
  attempt?: number
  /** Trace only: the caller's turn id. */
  utterance?: string
  /** This playback's first audio is sounding (any rung): the voice turn's timing mark. */
  onFirstAudio?: () => void
  /** The browser refused sound: this playback now waits for the user's tap. Return false to drop it. */
  onBlocked?: () => boolean
  /** An earlier part of this reply was heard: cutting this part, even one still waiting, interrupts it. */
  heardBefore?: boolean
  /** Audio already synthesized for this text (lib/voice-ack-cache.ts); null → synthesize as usual. */
  prerendered?: () => Promise<AudioBuffer | null>
}

/** Audio is playing again, so any earlier spoken-reply failure is over. */
function firstAudible(options: VoicePlaybackOptions | undefined) {
  clearVoiceSpeechFailure()
  options?.onFirstAudio?.()
}

// The playback the browser has not allowed yet, when nothing of its reply was heard.
let unheardSequence: null | number = null
// Gives up the clip waiting for the browser's tap (see `dropBlockedPlayback`).
let cancelBlocked: (() => void) | null = null

/** Hold this playback until the browser lets it be heard. False: stopped, or the page changed. */
async function audible(options: VoicePlaybackOptions): Promise<boolean> {
  const ownSequence = sequence
  unheardSequence = options.heardBefore ? null : ownSequence

  try {
    return await permitted(options, ownSequence)
  } finally {
    if (unheardSequence === ownSequence) {
      unheardSequence = null
    }
  }
}

async function permitted(options: VoicePlaybackOptions, ownSequence: number): Promise<boolean> {
  // A pause suspends the one context a tap unlocked, and asking for sound would resume it.
  if (hostHas('gestureGatedSound') && !(await whilePlaybackPaused(() => ownSequence !== sequence))) {
    return false
  }

  if (await soundAllowed()) {
    return ownSequence === sequence
  }

  if (ownSequence !== sequence) {
    return false
  }

  if (options.onBlocked?.() === false) {
    setVoicePlaybackState(currentState('idle'))

    return false
  }

  const { cancel, heard } = waitForSound()
  liveStops.add(cancel)
  cancelBlocked = cancel
  setVoicePlaybackState(currentState('blocked', options))
  const allowed = await heard
  liveStops.delete(cancel)

  if (cancelBlocked === cancel) {
    cancelBlocked = null
  }

  if (ownSequence !== sequence) {
    return false
  }

  setVoicePlaybackState(currentState(allowed ? 'preparing' : 'idle', allowed ? options : undefined))

  return allowed
}

/** Give up the clip that waits for the browser's tap, and only it: a clip queued behind it goes next. */
export function dropBlockedPlayback(): void {
  if (cancelBlocked) {
    cancelBlocked()
    setVoicePlaybackState(currentState('idle'))
  }
}

/** A streamed reply's context. The Webapp speaks through the one a gesture unlocked. */
const openSpeechContext = (rate?: number) =>
  hostHas('gestureGatedSound') ? sharedSpeechContext() : rate ? openPcmContext(rate) : new AudioContext()

/** Cut a streamed reply now. The shared context lives on: only this reply's sound is stopped. */
function closeSpeechPlayer(player: PcmPlayer, context: AudioContext) {
  soundingUntil.delete(context)

  if (hostHas('gestureGatedSound')) {
    player.release()
  } else {
    player.close()
  }
}

/** `context` plays speech from now until `until` (its clock, seconds). */
function markSounding(context: AudioContext, until: number) {
  soundingUntil.set(context, Math.max(soundingUntil.get(context) ?? 0, until))
}

/** Close a context this module opened, once its sound has faded out, and forget when it was going to stop. */
function endPlaybackContext(context: AudioContext | null, scheduler: null | PcmScheduler) {
  if (!context) {
    return
  }

  soundingUntil.delete(context)

  if (scheduler) {
    scheduler.close()
  } else {
    closePlaybackContext(context)
  }
}

/** Decode synthesized audio bytes (mp3, wav, ...) for later `prerendered` playback. */
export function decodeSpeechAudio(bytes: ArrayBuffer): Promise<AudioBuffer> {
  return sharedSpeechContext().decodeAudioData(bytes)
}

/** Play an already-decoded clip; resolves when it ended or was stopped. */
function playSpeechBuffer(buffer: AudioBuffer, speakableText: string, options: VoicePlaybackOptions): Promise<void> {
  const context = sharedSpeechContext()
  const source = context.createBufferSource()
  source.buffer = buffer
  source.connect(playbackInput(context))

  return new Promise<void>(resolve => {
    let endAudible = (): void => undefined

    const finish = () => {
      cancelStall()
      source.onended = null
      liveStops.delete(stop)
      endAudible()
      resolve()
    }

    const stop = () => {
      source.stop()
      soundingUntil.delete(context)
      finish()
    }

    // A context that never leaves `suspended` never fires `ended`.
    const cancelStall = pausableTimeout(finish, buffer.duration * 1_000 + PLAYBACK_STALL_MS)

    liveStops.add(stop)
    source.onended = finish
    source.start()
    markSounding(context, context.currentTime + buffer.duration)
    endAudible = markSpeechAudible(speakableText)
    setVoicePlaybackState(currentState('speaking', options))
    firstAudible(options)
  })
}

/** Mute (or unmute) every live reply without stopping it: the user may be talking over it. */
export function silenceVoicePlayback(next: boolean) {
  silenced = next
  setPlaybackMuted(next)
}

export function isVoicePlaybackSilenced(): boolean {
  return silenced
}

/** Speech is coming out right now: a scheduled source is playing, or the audio element is. */
export function isVoicePlaybackSounding(): boolean {
  for (const [context, until] of soundingUntil) {
    if (context.state === 'closed') {
      soundingUntil.delete(context)
    } else if (context.state === 'running' && context.currentTime < until) {
      return true
    }
  }

  return Boolean(currentAudio && !currentAudio.paused && !currentAudio.ended)
}

/** The reply is audible: sounding and not muted by a talk-over. The mic's echo evidence reads this. */
export function isVoiceReplyAudible(): boolean {
  return isVoicePlaybackSounding() && !silenced
}

/**
 * Stop everything audible. `reason` names the caller in the trace. Every stop advances `sequence`,
 * which the delivery sink samples to tell an outside interruption from a synthesis miss (see
 * `voicePlaybackStopToken`).
 */
export function stopVoicePlayback(reason = 'external') {
  cancelDeliveryWaiters()
  discardAllPrefetches()
  sequence += 1
  const stoppedUid = currentAudio ? 'audio' : '-'

  audioTrace('stop', `seq=${sequence} hadAudio=${stoppedUid} reason=${reason}`)
  bumpEpoch('stop')

  // Drain EVERY live playback, not just the newest. Each stop is idempotent
  // and unregisters itself; the snapshot keeps the iteration safe.
  for (const stop of [...liveStops]) {
    stop()
  }

  liveStops.clear()
  soundingUntil.clear()
  endAudibleSpeech()

  if (currentAudio) {
    audioTrace('audio:stop', `hash=${audioHash(String(currentAudio.currentSrc || ''))} src=${String(currentAudio.currentSrc || '').slice(0, 48)}`)
    currentAudio.pause()
    currentAudio.src = ''
    currentAudio.load()
    currentAudio = null
  }

  setVoicePlaybackState({
    audioElement: null,
    messageId: null,
    sequence,
    source: null,
    status: 'idle'
  })
}

// ---------------------------------------------------------------------------
// The USER stop: one control halts everything.
//
// `stopVoicePlayback()` cannot carry this meaning, because the playback functions call it themselves as
// a reset before every clip. `haltVoicePlayback()` also advances a token that the delivery core samples
// around each span; a changed token means the user silenced this turn, so the core does not go on to
// the next clip.
let haltToken = 0

/** A user Stop/barge: terminal for the turn in progress (see `voicePlaybackHaltToken`). */
export function haltVoicePlayback(): void {
  haltToken += 1
  audioTrace('halt', `token=${haltToken}`)
  // A user Stop ends a pause too (the internal pre-start stops below do not).
  clearPlaybackPause()
  // Unlike other stops, it also drops a client-direct reply that has made no sound yet.
  liveDismissals.forEach(dismiss => dismiss())
  stopVoicePlayback('halt')
}

/** Monotone token advanced ONLY by `haltVoicePlayback()`; sampled by the delivery core. */
export function voicePlaybackHaltToken(): number {
  return haltToken
}

/** Monotone token advanced by EVERY `stopVoicePlayback()` (Stop, barge, a lane's pre-start
 *  reset). Sampled around a clip: a change means the clip was stopped from outside. */
export function voicePlaybackStopToken(): number {
  return sequence
}

// ---------------------------------------------------------------------------
// Streaming path — /api/audio/speak-stream WebSocket, raw int16 PCM frames
// scheduled through Web Audio. Speech starts on the provider's first chunk
// instead of after full synthesis + base64 transfer.
// ---------------------------------------------------------------------------

/** Exported for tests: the (connection, profile) routing contract below is
 *  exactly what broke in the desktop-remote voice report — keep it pinned. */
export async function resolveSpeakStreamUrl(owner?: OwnerScope): Promise<null | string> {
  const desktop = window.hermesDesktop

  if (!desktop?.getConnection) {
    return null
  }

  try {
    // Mint a fresh credential (single-use ticket in OAuth mode) for the
    // ACTIVE (connection, profile) backend, then swap the gateway endpoint
    // for the PCM one — auth is shared across WS routes. A registry-scoped
    // remote MUST resolve through the *For bridges (same seam as
    // store/gateway's openSecondary): the bare getConnection/getGatewayWsUrl
    // pair answers for the v1 primary backend, which — when a registry
    // remote rides over a local install — is the LOCAL machine, so spoken
    // replies would synthesize with the local (often unconfigured) TTS
    // instead of the profile the user is actually talking to (#90051-adjacent
    // desktop-remote voice report, Aug 2026).
    const profile = owner?.profile || getApiRequestProfile()
    const connectionId = owner?.connectionId || getApiRequestConnection()

    // A host whose gateway ticket opens only `/api/ws` mints the stream its own ticket.
    if (desktop.getAudioWsUrl) {
      return await withTimeout(
        desktop.getAudioWsUrl({ connectionId, path: '/api/audio/speak-stream', profile }),
        RECONNECT_ATTEMPT_TIMEOUT_MS,
        `Timed out minting the speech stream URL for profile "${profile}"`
      )
    }

    // Both awaits below are IPC round-trips into the main process with no
    // timeout of their own (#93454) — a wedged main-process round-trip
    // otherwise hangs voice mode's "speaking" state forever instead of
    // falling back to playSpeechText. Bound the same way
    // store/gateway's openSecondary bounds the same *For/plain pair.
    const conn =
      connectionId && desktop.getConnectionFor
        ? await withTimeout(
            desktop.getConnectionFor({ connectionId, profile }),
            RECONNECT_ATTEMPT_TIMEOUT_MS,
            `Timed out connecting to profile "${profile}"`
          )
        : await withTimeout(
            desktop.getConnection(profile),
            RECONNECT_ATTEMPT_TIMEOUT_MS,
            `Timed out connecting to profile "${profile}"`
          )

    const wsDeps =
      connectionId && desktop.getGatewayWsUrlFor
        ? { getGatewayWsUrl: () => desktop.getGatewayWsUrlFor!({ connectionId, profile }) }
        : connectionId
          ? {}
          : desktop

    const wsUrl = await withTimeout(
      resolveGatewayWsUrl(wsDeps, conn),
      RECONNECT_ATTEMPT_TIMEOUT_MS + localTicketWaitMs(conn),
      `Timed out re-minting the gateway WebSocket URL for profile "${profile}"`
    )

    const url = new URL(wsUrl)

    if (!url.pathname.endsWith('/api/ws')) {
      return null
    }

    url.pathname = url.pathname.replace(/\/api\/ws$/, '/api/audio/speak-stream')

    // The backend resolves the TTS provider chain from this profile's
    // config/.env (same seam as /api/pty?profile=). A registry-minted URL may
    // already carry the BACKEND-namespace profile (sharedRemote scoping, SSH
    // remoteProfile aliasing) — never overwrite it with the desktop-side
    // routing alias.
    if (profile && !url.searchParams.has('profile')) {
      url.searchParams.set('profile', profile)
    }

    return url.toString()
  } catch {
    return null
  }
}

export interface SpeechStreamSession {
  /** Feed more reply text as it streams in. Safe after `finish` (no-op). */
  append: (text: string) => void
  /** Release a sealed bubble's tail without ending the turn (client-direct). */
  flush?: () => void
  /** No more text coming — resolves `done` once the audio drains. */
  finish: () => void
  /**
   * 'done'        — audio fully played to its end.
   * 'interrupted' — stopped before it completed (a Stop, a teardown). Distinct from 'done', or a
   *                 clip nobody heard would be recorded as heard.
   * 'fallback'    — no audio ever produced; caller should speak the accumulated
   *                 text through `playSpeechText` instead.
   */
  done: Promise<'done' | 'fallback' | 'interrupted'>
}

// Client-direct path (lib/voice-direct-speech.ts): synthesize on the DESKTOP
// with the profile's own TTS provider, pipelined and streaming where the wire
// allows. Barge-in reaches it through the same liveStops drain.
function openDirectSession(tts: DirectTtsConfig, options: VoicePlaybackOptions): SpeechStreamSession {
  return openClientDirectSpeechSession(tts, {
    onFailure: reportVoiceSpeechFailure,
    closePlayer: closeSpeechPlayer,
    openContext: openSpeechContext,
    output: playbackInput,
    sounding: markSounding,
    onFirstAudio: () => {
      setVoicePlaybackState(currentState('speaking', options))
      firstAudible(options)
    },
    track: stop => {
      const dismiss = () => stop(true)
      liveStops.add(stop)
      liveDismissals.add(dismiss)

      return () => {
        liveStops.delete(stop)
        liveDismissals.delete(dismiss)
      }
    }
  })
}

/**
 * Open a live speech session: one WebSocket + one AudioContext for a whole
 * reply. Text is appended as LLM deltas arrive; the server cuts sentences and
 * streams PCM back while generation continues, so speech overlaps the text
 * stream (ChatGPT-style) with no per-sentence connection or synthesis gaps.
 */
function openSpeechStream(wsUrl: string, options: VoicePlaybackOptions): SpeechStreamSession {
  const ws = openGatewaySocket(wsUrl)
  ws.binaryType = 'arraybuffer'

  const epoch = bumpEpoch('openSpeechStream')
  const utter = describeUtterance(options)
  let wsChunk = 0

  audioTrace(
    'session:ws-pcm',
    `epoch=${epoch} utter=${utter} attempt=${attemptOf(options)} url=${wsUrl.replace(/[?&]ticket=[^&]*/, 'ticket=<redacted>').slice(0, 72)}`
  )

  let context: AudioContext | null = null
  let scheduler: null | PcmScheduler = null
  let streamRate = 24_000
  let started = false
  let settled = false
  let finished = false
  let sentText = ''
  const pendingSends: string[] = []

  let settle: (value: 'done' | 'fallback' | 'interrupted') => void = () => undefined

  // stopVoicePlayback() → immediate barge-in: kill the socket (the server
  // aborts synthesis on disconnect) and the audio context (cuts sound now).
  // Registered until settle, so a barge always reaches this session even
  // while another playback is live alongside it (#91991).
  //
  // A stop is NOT a completion: if no PCM ever reached the speaker the clip
  // was never heard, so it resolves 'interrupted' — reporting 'done' here made
  // the delivery core commit an unheard span as PLAYED and never re-speak it.
  // A clip stopped AFTER audio started stays 'done' (audio truth).
  const stop = () => settle(started ? 'done' : 'interrupted')

  const done = new Promise<'done' | 'fallback' | 'interrupted'>(resolve => {
    settle = value => {
      if (settled) {
        return
      }

      settled = true
      liveStops.delete(stop)

      audioTrace('session:settle', `epoch=${epoch} kind=ws-pcm value=${value} started=${started} utter=${utter}`)

      try {
        ws.close()
      } catch {
        // already closed
      }

      endPlaybackContext(context, scheduler)
      context = null
      resolve(value)
    }
  })

  const send = (frame: object) => {
    const data = JSON.stringify(frame)

    if (ws.readyState === WebSocket.OPEN) {
      ws.send(data)
    } else if (ws.readyState === WebSocket.CONNECTING) {
      pendingSends.push(data)
    }
  }

  liveStops.add(stop)

  // PCM frames carry no text, so which sentence is audible mid-stream is
  // unknown. Only a reply the server ended (`end`) and that drained played all
  // of it: then, and only then, its text was audible (the voice echo guard).
  const finishWhenDrained = (complete = false) => {
    // Deferred while paused: the scheduled audio does not advance then.
    pausableTimeout(() => {
      if (complete && started && !settled) {
        markSpeechAudible(sanitizeTextForSpeech(sentText))()
      }

      settle('done')
    }, (scheduler?.remainingMs() ?? 0) + 100)
  }

  const schedule = (data: ArrayBuffer) => {
    if (!context) {
      return
    }

    scheduler ??= createPcmScheduler(context, streamRate)

    if (!scheduler.push(new Uint8Array(data))) {
      return
    }

    markSounding(context, context.currentTime + scheduler.remainingMs() / 1_000)
    wsChunk += 1
    audioTrace('audio:play', `uid=ws#${epoch}.${wsChunk}@${attemptOf(options)} kind=ws-pcm rate=${streamRate} utter=${utter}`)

    if (!started) {
      started = true
      setVoicePlaybackState(currentState('speaking', options))
      firstAudible(options)
    }
  }

  ws.onopen = () => {
    pendingSends.splice(0).forEach(data => ws.send(data))
  }

  ws.onmessage = event => {
    if (typeof event.data !== 'string') {
      schedule(event.data as ArrayBuffer)

      return
    }

    let frame: { channels?: number; error?: string; sample_rate?: number; type?: string }

    try {
      frame = JSON.parse(event.data) as typeof frame
    } catch {
      return
    }

    if (frame.type === 'start') {
      streamRate = frame.sample_rate || 24_000
      // The output layer resumes an autoplay-suspended context (a wake-word turn) unless paused.
      context = openPlaybackContext(streamRate)
      scheduler = null

      if (!context) {
        settle(started ? 'done' : 'fallback')
      }
    } else if (frame.type === 'end') {
      finishWhenDrained(true)
    } else if (frame.type === 'fallback') {
      // The server says why synthesis produced nothing (a rejected key, ...).
      if (frame.error) {
        reportVoiceSpeechFailure(new Error(frame.error))
      }

      settle(started ? 'done' : 'fallback')
    }
  }

  // A drop before any audio means the endpoint is unavailable (old backend,
  // auth, network) → fall back. After audio started, replaying the whole
  // message via POST would stutter — treat what played as the playback.
  ws.onerror = () => settle(started ? 'done' : 'fallback')
  ws.onclose = () => (started ? finishWhenDrained() : settle('fallback'))

  return {
    // Raw deltas — the server strips markdown/emoji per *sentence*, which is
    // the only safe granularity when constructs span delta boundaries.
    append: text => {
      if (text && !finished && !settled) {
        sentText += text
        send({ text })
      }
    },
    finish: () => {
      if (!finished && !settled) {
        finished = true
        send({ done: true })
      }
    },
    done
  }
}

/**
 * Live-speak an in-progress reply: open a session, then `append` deltas and
 * `finish` when generation completes. Ladder: client-direct synthesis with
 * the profile's own TTS (lowest hops — reply text is already streaming here,
 * audio goes provider → speaker without touching the gateway link) → the
 * gateway speak-stream WS relay → null (caller falls back to whole-text
 * `playSpeechText`).
 */
export async function startSpeechStream(options: VoicePlaybackOptions): Promise<null | SpeechStreamSession> {
  const startSequence = sequence
  audioTrace(
    'open:stream',
    `utter=${describeUtterance(options)} attempt=${attemptOf(options)} epoch=${playbackEpoch} kind=startSpeechStream`
  )

  if (!(await audible(options))) {
    return null
  }

  const direct = await directTtsConfig(options).catch(() => null)

  if (direct) {
    // A stop (barge-in, Stop button, another playback) landed while the
    // direct TTS config was resolving — do not resurrect stopped playback.
    if (sequence !== startSequence) {
      return null
    }

    audioTrace('rung:client-direct', `utter=${describeUtterance(options)} attempt=${attemptOf(options)}`)
    stopVoicePlayback('stream-start')
    setVoicePlaybackState(currentState('preparing', options))

    const session = openDirectSession(direct, options)
    const sessionSequence = sequence

    void session.done.then(outcome => {
      // A settled session must not reset the state of a NEWER playback —
      // only write idle when no other playback started since this one.
      if (outcome === 'done' && sessionSequence === sequence) {
        setVoicePlaybackState(currentState('idle'))
      }
    })

    return session
  }

  const wsUrl = await resolveSpeakStreamUrl(options)

  if (!wsUrl) {
    audioTrace('rung:none', `utter=${describeUtterance(options)} attempt=${attemptOf(options)} reason=no-direct-no-wsurl`)

    return null
  }

  // A stop (barge-in, Stop button, another playback) landed while the
  // stream URL was resolving — do not resurrect playback that was already
  // stopped. This is the reported overlap (#91991): barge + next-turn open
  // crossing the async discovery gap previously orphaned the older session.
  if (sequence !== startSequence) {
    return null
  }

  audioTrace('rung:ws-relay', `utter=${describeUtterance(options)} attempt=${attemptOf(options)}`)
  stopVoicePlayback('stream-start')
  setVoicePlaybackState(currentState('preparing', options))

  const session = openSpeechStream(wsUrl, options)
  const sessionSequence = sequence

  void session.done.then(outcome => {
    // A settled session must not reset the state of a NEWER playback — only
    // write idle when no other playback started since this one was created.
    if (outcome === 'done' && sessionSequence === sequence) {
      setVoicePlaybackState(currentState('idle'))
    }
  })

  return session
}

/** One-shot playback of complete text over the streaming WS. */
function playSpeechStream(wsUrl: string, text: string, options: VoicePlaybackOptions): Promise<'fallback' | 'played'> {
  const session = openSpeechStream(wsUrl, options)
  session.append(text)
  session.finish()

  return session.done.then(outcome => (outcome === 'done' ? 'played' : 'fallback'))
}

async function playSpeechDataUrl(
  speakableText: string,
  options: VoicePlaybackOptions,
  isCurrent: () => boolean,
  prefetchedUrl?: string
): Promise<boolean> {
  const response = prefetchedUrl ? { data_url: prefetchedUrl } : await speakText(speakableText, options)

  if (!isCurrent()) {
    audioTrace(
      'audio:abandon',
      `kind=data-url reason=not-current utter=${describeUtterance(options)} attempt=${attemptOf(options)} hash=${audioHash(String(response.data_url || ''))}`
    )

    return false
  }

  const audio = speechElement(response.data_url)
  let endAudible = (): void => undefined
  const uid = `du#${playbackEpoch}.0@${attemptOf(options)}`
  const hash = audioHash(String(response.data_url || ''))

  audioTrace(
    'audio:create',
    `uid=${uid} ch=0 attempt=${attemptOf(options)} hash=${hash} kind=data-url urlLen=${String(response.data_url || '').length} utter=${describeUtterance(options)}`
  )
  currentAudio = audio

  // Set once play() has been invoked. A later sequence bump must not report an audible clip as never
  // started, or the caller retries it and the listener hears it twice.
  let emitted = false

  await new Promise<void>((resolve, reject) => {
    let cancelStall: (() => void) | null = null

    // Registered until cleanup so stopVoicePlayback() reaches this element
    // even while a streaming session is live alongside it (#91991).
    const stop = () => {
      cleanup()
      resolve()
    }

    const cleanup = () => {
      cancelStall?.()
      cancelStall = null
      releaseElement(audio)

      audio.removeEventListener('ended', onEnded)
      audio.removeEventListener('error', onError)
      audio.removeEventListener('timeupdate', armStall)
      liveStops.delete(stop)
      endAudible()
    }

    // Re-armed on every timeupdate; deferred while paused (a paused element sends none).
    const armStall = () => {
      cancelStall?.()
      cancelStall = pausableTimeout(() => {
        cleanup()
        reject(new Error('Playback stalled'))
      }, PLAYBACK_STALL_MS)
    }

    const onEnded = () => {
      audioTrace('audio:ended', `uid=${uid} hash=${hash} kind=data-url`)
      cleanup()
      resolve()
    }

    const onError = () => {
      audioTrace('audio:error', `uid=${uid} hash=${hash} kind=data-url`)
      cleanup()
      reject(new Error('Playback failed'))
    }

    liveStops.add(stop)

    audio.addEventListener('ended', onEnded, { once: true })
    audio.addEventListener('error', onError, { once: true })
    audio.addEventListener('timeupdate', armStall)
    armStall()
    // A wake-word-started turn has no user gesture, so the autoplay policy can
    // reject the first play() with NotAllowedError. Electron chat windows set
    // autoplayPolicy: no-user-gesture-required to prevent this, but retry once
    // after resuming a shared AudioContext as a fallback for other surfaces
    // (dashboard-embedded) so the first reply isn't silently dropped.
    //
    // `speaking` and the echo guard's audible span wait for play() to resolve:
    // a rejected device played nothing, so it must not look audible.
    const onPlaying = () => {
      if (!liveStops.has(stop) || !isCurrent()) {
        return
      }

      endAudible = markSpeechAudible(speakableText)
      setVoicePlaybackState(currentState('speaking', options, audio))
      firstAudible(options)
    }

    void playElement(audio).then(onPlaying, async () => {
      try {
        await unlockAutoplay()
        await playElement(audio)
        onPlaying()
      } catch {
        onError()
      }
    })
    audioTrace('audio:play', `uid=${uid} hash=${hash} kind=data-url`)
    emitted = true
  })

  if (!emitted) {
    return false
  }

  currentAudio = null

  return true
}

export async function playSpeechText(text: string, options: VoicePlaybackOptions): Promise<boolean> {
  const requestId = (playRequestSeq += 1)

  // A read-aloud delivery clip must never cut off the clip already speaking: it waits for the
  // speaker. Every other start (Read aloud on a message, a voice turn) takes it over at once.
  if (!options.queued) {
    stopVoicePlayback('start')
  }

  const holder = options.queued ? await acquireDeliverySpeaker() : takeSpeaker()

  if (!holder) {
    audioTrace(
      'open:whole-cancelled',
      `req=${requestId} utter=${describeUtterance(options)} attempt=${attemptOf(options)} reason=stopped-while-queued`
    )

    return false
  }

  audioTrace(
    'open:whole',
    `req=${requestId} utter=${describeUtterance(options)} attempt=${attemptOf(options)} epoch=${playbackEpoch} len=${text.length}`
  )

  // Held until the clip settles, so the next queued start cannot overlap it.
  const ownSequence = sequence

  try {
    // A clip cut from outside did not play, whichever rung was speaking it.
    return (await startSpeechText(text, options)) && ownSequence === sequence
  } finally {
    releaseSpeaker(holder)
  }
}

/** The prerendered rung: whether the clip played through, or null when there is no clip. */
async function playPrerendered(
  speakableText: string,
  options: VoicePlaybackOptions,
  isCurrent: () => boolean
): Promise<boolean | null> {
  const clip = options.prerendered ? await options.prerendered().catch(() => null) : null

  if (!clip || !isCurrent()) {
    return null
  }

  await playSpeechBuffer(clip, speakableText, options)

  if (!isCurrent()) {
    return false
  }

  setVoicePlaybackState(currentState('idle'))

  return true
}

/** The prefetch rung: audio synthesized while the previous span played. Null when there is no
 *  usable buffer, so the ordinary ladder speaks the span. */
async function playPrefetched(
  speakableText: string,
  options: VoicePlaybackOptions,
  isCurrent: () => boolean
): Promise<boolean | null> {
  const prefetched = await consumePrefetch(options, speakableText)

  if (!prefetched || !isCurrent()) {
    return null
  }

  if (prefetched.dataUrl) {
    audioTrace('prefetch:use', `key=${prefetched.key} epoch=${prefetched.epoch} kind=data-url`)
    const played = await playSpeechDataUrl(speakableText, options, isCurrent, prefetched.dataUrl)

    if (played) {
      setVoicePlaybackState(currentState('idle'))
    }

    return played
  }

  const outcome = await playPrefetchedBuffer(prefetched, options, isCurrent)

  audioTrace(
    'whole-outcome:prefetch',
    `utter=${describeUtterance(options)} attempt=${attemptOf(options)} outcome=${outcome}`
  )

  if (outcome === 'done' && isCurrent()) {
    setVoicePlaybackState(currentState('idle'))
  }

  return outcome === 'fallback' ? null : outcome === 'done'
}

async function startSpeechText(text: string, options: VoicePlaybackOptions): Promise<boolean> {
  const speakableText = sanitizeTextForSpeech(text)

  if (!speakableText) {
    return false
  }

  const ownSequence = sequence
  const isCurrent = () => ownSequence === sequence

  setVoicePlaybackState(currentState('preparing', options))

  try {
    if (!(await audible(options))) {
      return false
    }

    const prerendered = await playPrerendered(speakableText, options, isCurrent)

    if (prerendered !== null) {
      return prerendered
    }

    const prefetched = await playPrefetched(speakableText, options, isCurrent)

    if (prefetched !== null) {
      return prefetched
    }

    // Ladder: client-direct synthesis (profile's own TTS, no gateway audio
    // hop) → streaming WS relay → POST data-URL fallback.
    const direct = options.syncOnly ? null : await directTtsConfig(options).catch(() => null)

    if (direct && isCurrent()) {
      audioTrace('rung:whole-client-direct', `utter=${describeUtterance(options)} attempt=${attemptOf(options)} len=${speakableText.length}`)
      const session = openDirectSession(direct, options)
      session.append(speakableText)
      session.finish()

      const outcome = await session.done

      audioTrace('whole-outcome:client-direct', `utter=${describeUtterance(options)} attempt=${attemptOf(options)} outcome=${outcome}`)

      if (outcome === 'done') {
        // 'done' means audio was emitted, so a stop that lands now must not report the clip as unplayed
        // (the caller would play it again). Only the idle state depends on this still being current.
        if (isCurrent()) {
          setVoicePlaybackState(currentState('idle'))
        }

        return true
      }
    }

    if (!isCurrent()) {
      return false
    }

    const streamUrl = options.syncOnly ? null : await resolveSpeakStreamUrl(options)

    if (streamUrl && isCurrent()) {
      audioTrace('rung:whole-ws-relay', `utter=${describeUtterance(options)} attempt=${attemptOf(options)}`)
      const outcome = await playSpeechStream(streamUrl, speakableText, options)

      audioTrace('whole-outcome:ws-relay', `utter=${describeUtterance(options)} attempt=${attemptOf(options)} outcome=${outcome}`)

      if (outcome === 'played') {
        // Same audio-truth rule as client-direct: 'played' means PCM was
        // emitted; a later sequence bump must not rewrite that to not-started.
        if (isCurrent()) {
          setVoicePlaybackState(currentState('idle'))
        }

        return true
      }
    }

    if (!isCurrent()) {
      return false
    }

    const played = await playSpeechDataUrl(speakableText, options, isCurrent)

    audioTrace('whole-outcome:data-url', `utter=${describeUtterance(options)} attempt=${attemptOf(options)} played=${played} req-current=${isCurrent()}`)

    if (played) {
      setVoicePlaybackState(currentState('idle'))
    }

    return played
  } catch (error) {
    if (isCurrent()) {
      currentAudio = null
      setVoicePlaybackState(currentState('idle'))
      // The last rung failed: the reply stays text, and the voice strip says why.
      reportVoiceSpeechFailure(error)
    }

    throw error
  }
}

// ---------------------------------------------------------------------------
// Interruption latch — the next prompt.submit carries `interrupted: true` so
// the model knows its spoken reply was cut off (it can react: "rude!").
// Marked by the barge-in paths (VAD, typing over playback); TTL'd so a stale
// barge never annotates an unrelated message minutes later.
// ---------------------------------------------------------------------------

const INTERRUPT_TTL_MS = 120_000
let interruptedAt: null | number = null

export function markVoicePlaybackInterrupted() {
  // A reply still waiting for the browser's permission was never heard, so nothing was cut off.
  if (unheardSequence === sequence) {
    return
  }

  interruptedAt = Date.now()
}

/** Cut a voice chat's spoken reply because the user moved on. Read-aloud keeps reading: only its
 *  own Stop silences it. A reply still waiting for the browser's tap is dropped, whoever speaks it. */
export function interruptVoiceChatReply() {
  const { source, status } = $voicePlayback.get()

  if (status === 'blocked' || (status !== 'idle' && source !== 'read-aloud')) {
    markVoicePlaybackInterrupted()
    stopVoicePlayback('interrupted')
  }
}

export function takeVoicePlaybackInterrupted(): boolean {
  const at = interruptedAt
  interruptedAt = null

  return at !== null && Date.now() - at < INTERRUPT_TTL_MS
}
