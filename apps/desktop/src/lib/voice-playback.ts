import { resolveGatewayWsUrl } from '@hermes/shared'

import { openGatewaySocket } from '@/api/canonical-protocol'
import type { OwnerScope } from '@/api/client'
import { getApiRequestConnection, getApiRequestProfile, speakText } from '@/hermes'
import { hostHas } from '@/lib/host-capabilities'
import { fadeGain, openPcmContext, pcm16ToFloat32, PcmPlayer } from '@/lib/pcm-player'
import { endAudibleSpeech, markSpeechAudible } from '@/lib/voice-audible-speech'
import { directTtsConfig, type DirectTtsConfig } from '@/lib/voice-client-direct'
import { openClientDirectSpeechSession } from '@/lib/voice-direct-speech'
import { sharedSpeechContext, soundAllowed, speechElement, waitForSound } from '@/lib/voice-sound-gate'
import { clearVoiceSpeechFailure, reportVoiceSpeechFailure } from '@/lib/voice-speech-failure'
import { localTicketWaitMs, RECONNECT_ATTEMPT_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'
import {
  $voicePlayback,
  setVoicePlaybackState,
  type VoicePlaybackSource,
  type VoicePlaybackState
} from '@/store/voice-playback'

import { sanitizeTextForSpeech } from './speech-text'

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
const outputs = new Map<AudioContext, GainNode>()
// When each playback context's last scheduled speech ends (its own clock, seconds). The playback
// status stays 'speaking' for a whole session, through a tool run's silence; this is when audio
// actually comes out of the speakers.
const soundingUntil = new Map<AudioContext, number>()
let claimTurnKey: string | null = null
let inFlight: { done: Promise<boolean>; turnKey: string } | null = null
// Bumped by every real stop. A queued segment captured the epoch it was queued
// in; if it moved by the time its turn comes, the user (or a newer reply) cut
// the reply and the segment must not start.
let stopEpoch = 0
let queueTail: { done: Promise<boolean>; epoch: number } | null = null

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
  /** Stable across a live-id rewrite. A second start of this turn must not stop the first. */
  turnKey?: string
  /** One of several messages of the same reply: play after the one already
   *  playing finishes (in order) instead of stopping it. A stop drops the rest. */
  queue?: boolean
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
  setVoicePlaybackState(currentState('blocked', options))
  const allowed = await heard
  liveStops.delete(cancel)

  if (ownSequence !== sequence) {
    return false
  }

  setVoicePlaybackState(currentState(allowed ? 'preparing' : 'idle', allowed ? options : undefined))

  return allowed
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

/** Decode synthesized audio bytes (mp3, wav, ...) for later `prerendered` playback. */
export function decodeSpeechAudio(bytes: ArrayBuffer): Promise<AudioBuffer> {
  return sharedSpeechContext().decodeAudioData(bytes)
}

/** Play an already-decoded clip; resolves when it ended or was stopped. */
function playSpeechBuffer(buffer: AudioBuffer, speakableText: string, options: VoicePlaybackOptions): Promise<void> {
  const context = sharedSpeechContext()
  const source = context.createBufferSource()
  source.buffer = buffer
  source.connect(speechOutput(context))

  return new Promise<void>(resolve => {
    let endAudible = (): void => undefined

    const finish = () => {
      window.clearTimeout(stall)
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
    const stall = window.setTimeout(finish, buffer.duration * 1_000 + PLAYBACK_STALL_MS)

    liveStops.add(stop)
    source.onended = finish
    source.start()
    markSounding(context, context.currentTime + buffer.duration)
    endAudible = markSpeechAudible(speakableText)
    setVoicePlaybackState(currentState('speaking', options))
    firstAudible(options)
  })
}

/** Where a playback context's speech goes: one gain per context, muted while silenced. */
function speechOutput(context: AudioContext): AudioNode {
  for (const known of outputs.keys()) {
    if (known.state === 'closed') {
      outputs.delete(known)
    }
  }

  let output = outputs.get(context)

  if (!output) {
    output = context.createGain()
    output.gain.value = silenced ? 0 : 1
    output.connect(context.destination)
    outputs.set(context, output)
  }

  return output
}

/** Mute (or unmute) every live reply without stopping it: the user may be talking over it. */
export function silenceVoicePlayback(next: boolean) {
  silenced = next

  for (const [context, output] of outputs) {
    fadeGain(context, output, next ? 0 : 1)
  }

  if (currentAudio) {
    currentAudio.muted = next
  }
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

/** The Stop button: unlike other stops, it also drops a client-direct reply that has made no sound yet. */
export function dismissVoicePlayback() {
  liveDismissals.forEach(dismiss => dismiss())
  stopVoicePlayback()
}

export function stopVoicePlayback() {
  stopEpoch += 1
  haltPlayback()
}

/** Silence everything live without invalidating queued segments (a queued
 *  segment halts the drained predecessor's leftovers before it starts). */
function haltPlayback() {
  inFlight = null
  sequence += 1

  // Drain EVERY live playback, not just the newest. Each stop is idempotent
  // and unregisters itself; the snapshot keeps the iteration safe.
  for (const stop of [...liveStops]) {
    stop()
  }

  liveStops.clear()
  soundingUntil.clear()
  endAudibleSpeech()

  if (currentAudio) {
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
   * 'done'    — audio fully played (or barged via stopVoicePlayback)
   * 'fallback'— no audio ever produced; caller should speak the accumulated
   *             text through `playSpeechText` instead.
   */
  done: Promise<'done' | 'fallback'>
}

// Client-direct path (lib/voice-direct-speech.ts): synthesize on the DESKTOP
// with the profile's own TTS provider, pipelined and streaming where the wire
// allows. Barge-in reaches it through the same liveStops drain.
function openDirectSession(tts: DirectTtsConfig, options: VoicePlaybackOptions): SpeechStreamSession {
  return openClientDirectSpeechSession(tts, {
    onFailure: reportVoiceSpeechFailure,
    closePlayer: closeSpeechPlayer,
    openContext: openSpeechContext,
    output: speechOutput,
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

  let context: AudioContext | null = null
  let player: null | PcmPlayer = null
  let streamRate = 24_000
  let carry: null | Uint8Array = null
  let started = false
  let settled = false
  let finished = false
  let sentText = ''
  const pendingSends: string[] = []

  let settle: (value: 'done' | 'fallback') => void = () => undefined

  // stopVoicePlayback() → immediate barge-in: kill the socket (the server
  // aborts synthesis on disconnect) and the audio context (cuts sound now).
  // Registered until settle, so a barge always reaches this session even
  // while another playback is live alongside it (#91991).
  const stop = () => settle('done')

  const done = new Promise<'done' | 'fallback'>(resolve => {
    settle = value => {
      if (settled) {
        return
      }

      settled = true
      liveStops.delete(stop)

      try {
        ws.close()
      } catch {
        // already closed
      }

      if (player && context) {
        closeSpeechPlayer(player, context)
      }

      player = null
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
    const remainingMs = context && player ? Math.max(0, player.end - context.currentTime) * 1_000 : 0

    window.setTimeout(() => {
      if (complete && started && !settled) {
        markSpeechAudible(sanitizeTextForSpeech(sentText))()
      }

      settle('done')
    }, remainingMs + 100)
  }

  const schedule = (data: ArrayBuffer) => {
    if (!context || !player) {
      return
    }

    // Provider chunks are not sample-aligned — carry any odd byte over.
    let bytes = new Uint8Array(data)

    if (carry) {
      const joined = new Uint8Array(carry.length + bytes.length)
      joined.set(carry)
      joined.set(bytes, carry.length)
      bytes = joined
      carry = null
    }

    const usable = bytes.length - (bytes.length % 2)

    if (bytes.length !== usable) {
      carry = bytes.slice(usable)
    }

    if (!usable) {
      return
    }

    player.play(pcm16ToFloat32(bytes), streamRate)
    markSounding(context, player.end)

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
      context = openSpeechContext(streamRate)
      player = new PcmPlayer(context, speechOutput(context))

      // Autoplay policy can hand back a suspended context when playback wasn't
      // started by a user gesture (e.g. a wake-word-started voice turn). Resume
      // it so the first reply is audible instead of silently buffering. Electron
      // chat windows also set autoplayPolicy: no-user-gesture-required, but the
      // dashboard-embedded surface relies on this resume.
      if (context.state === 'suspended') {
        void context.resume().catch(() => undefined)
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

    stopVoicePlayback()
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
    return null
  }

  // A stop (barge-in, Stop button, another playback) landed while the
  // stream URL was resolving — do not resurrect playback that was already
  // stopped. This is the reported overlap (#91991): barge + next-turn open
  // crossing the async discovery gap previously orphaned the older session.
  if (sequence !== startSequence) {
    return null
  }

  stopVoicePlayback()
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
  isCurrent: () => boolean
): Promise<boolean> {
  const response = await speakText(speakableText, options)

  if (!isCurrent()) {
    return false
  }

  const audio = speechElement(response.data_url)
  audio.muted = silenced
  currentAudio = audio
  let endAudible = (): void => undefined

  await new Promise<void>((resolve, reject) => {
    let stall: number | null = null

    // Registered until cleanup so stopVoicePlayback() reaches this element
    // even while a streaming session is live alongside it (#91991).
    const stop = () => {
      cleanup()
      resolve()
    }

    const cleanup = () => {
      if (stall !== null) {
        window.clearTimeout(stall)
        stall = null
      }

      audio.removeEventListener('ended', onEnded)
      audio.removeEventListener('error', onError)
      audio.removeEventListener('timeupdate', armStall)
      liveStops.delete(stop)
      endAudible()
    }

    const armStall = () => {
      if (stall !== null) {
        window.clearTimeout(stall)
      }

      stall = window.setTimeout(() => {
        cleanup()
        reject(new Error('Playback stalled'))
      }, PLAYBACK_STALL_MS)
    }

    const onEnded = () => {
      cleanup()
      resolve()
    }

    const onError = () => {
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

    void audio.play().then(onPlaying, async () => {
      try {
        await unlockAutoplay()
        await audio.play()
        onPlaying()
      } catch {
        onError()
      }
    })
  })

  if (!isCurrent()) {
    return false
  }

  currentAudio = null

  return true
}

export async function playSpeechText(text: string, options: VoicePlaybackOptions): Promise<boolean> {
  if (options.turnKey && (claimTurnKey === options.turnKey || inFlight?.turnKey === options.turnKey)) {
    return inFlight?.turnKey === options.turnKey ? inFlight.done : Promise.resolve(true)
  }

  // Queued segment (several messages of one reply): wait for the one playing
  // instead of stopping it. Only a real stop (barge-in, Stop, another turn's
  // start) bumps `stopEpoch`, and that drops everything still waiting.
  const queued = options.queue && queueTail && queueTail.epoch === stopEpoch ? queueTail : null
  const epoch = stopEpoch

  const previousClaim = claimTurnKey
  claimTurnKey = options.turnKey ?? null

  try {
    let done: Promise<boolean>

    if (queued) {
      done = queued.done
        .catch(() => false)
        .then(() => {
          if (epoch !== stopEpoch) {
            return false
          }

          haltPlayback()

          return startSpeechText(text, options)
        })
    } else {
      stopVoicePlayback()
      done = startSpeechText(text, options)
    }

    if (options.queue) {
      const tail = { done, epoch: stopEpoch }

      queueTail = tail
      void done
        .finally(() => {
          if (queueTail === tail) {
            queueTail = null
          }
        })
        .catch(() => undefined)
    }

    if (options.turnKey) {
      inFlight = { done, turnKey: options.turnKey }
      void done.finally(() => {
        if (inFlight?.done === done) {
          inFlight = null
        }
      })
    }

    return done
  } finally {
    if (claimTurnKey === (options.turnKey ?? null)) {
      claimTurnKey = previousClaim
    }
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

    // Ladder: prerendered clip → client-direct synthesis (profile's own TTS,
    // no gateway audio hop) → streaming WS relay → POST data-URL fallback.
    const prerendered = await playPrerendered(speakableText, options, isCurrent)

    if (prerendered !== null) {
      return prerendered
    }

    const direct = options.syncOnly ? null : await directTtsConfig(options).catch(() => null)

    if (direct && isCurrent()) {
      const session = openDirectSession(direct, options)
      session.append(speakableText)
      session.finish()

      const outcome = await session.done

      if (outcome === 'done') {
        if (!isCurrent()) {
          return false
        }

        setVoicePlaybackState(currentState('idle'))

        return true
      }
    }

    if (!isCurrent()) {
      return false
    }

    const streamUrl = options.syncOnly ? null : await resolveSpeakStreamUrl(options)

    if (streamUrl && isCurrent()) {
      const outcome = await playSpeechStream(streamUrl, speakableText, options)

      if (outcome === 'played') {
        if (!isCurrent()) {
          return false
        }

        setVoicePlaybackState(currentState('idle'))

        return true
      }
    }

    if (!isCurrent()) {
      return false
    }

    const played = await playSpeechDataUrl(speakableText, options, isCurrent)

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

export function isVoicePlaybackActive() {
  return $voicePlayback.get().status !== 'idle'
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

export function takeVoicePlaybackInterrupted(): boolean {
  const at = interruptedAt
  interruptedAt = null

  return at !== null && Date.now() - at < INTERRUPT_TTL_MS
}
