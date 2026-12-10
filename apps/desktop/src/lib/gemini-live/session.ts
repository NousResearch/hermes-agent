import { type OwnerScope, ownerScoped } from '@/api/client'
import { hermesApi } from '@/hermes'
import type { PrimedLiveAudio } from '@/lib/live-audio'
import {
  type LiveHistoryMessage,
  type LiveTranscriptFragment,
  type LiveVoiceTransport,
  toLiveHistory,
  type VoiceLiveHandlers
} from '@/lib/voice-live'

import { type ConnectionHost, SessionConnection, type TokenRequest } from './connection'
import { GeminiDelegationBridge } from './delegation-bridge'
import { FrameChain, type FrameIngress } from './frame-dispatch'
import {
  audioStreamEndMessage,
  type GeminiLiveTokenResponse,
  type GeminiServerEvent,
  parseTokenResponse
} from './protocol'
import { ReplyOutput } from './reply-output'
import { pcm16Rms, SessionAudio, SPEECH_RMS_THRESHOLD } from './session-audio'
import type { GeminiSocket } from './socket'
import { LiveTranscriptPublishPacer } from './transcript-pacer'
import { GeminiTurnState, RESULT_USER_QUIET_MS } from './turn-state'
import { GeminiUplink, type UplinkAudioContext } from './uplink'

/**
 * Gemini Live as a `LiveVoiceTransport`: full-duplex speech over one WebSocket that DELEGATES real work to
 * Hermes. The browser talks to Google directly with a short-lived token minted by the backend (the API key
 * never reaches the renderer; the persona, voice, tools and seeded history are locked into the token), so
 * the client setup is only the model name. This class wires the parts together; each owns one concern:
 *
 * - `connection.ts`: the serving socket, the replacement beside it, resume handles (a replacement's handle
 *   is only a candidate until the swap), the `goAway`/drop/stall handoff and the expired-handle one-shot.
 * - `session-audio.ts`: the unlock lease, context, player, capture and lifecycle watcher, replaced as a unit
 *   when the browser closes the context; `frame-dispatch.ts`: one promise chain for frame order.
 * - `reply-output.ts`: byte alignment, player hand-off and the speaking pill. `turn-state.ts`,
 *   `delegation-bridge.ts`, `transcript-pacer.ts` and `uplink.ts` as named in `index.ts`.
 *
 * Flow. `start()` claims the audio primed inside the user's tap (or primes it), mints a token (fresh:
 * `{history}`), opens the socket and waits for `setupComplete`; only then does the microphone start, the
 * lifecycle watcher run its first check (so an already suspended context or muted track pauses instead of
 * silently listening) and `start()` resolve. Nothing is sent from the microphone or delegated before that.
 *
 * Turn generations. A server `interrupted` drops the rest of its own frame. A manual Interrupt or a pause is
 * local: it bumps `localEpoch` (as does leaving a pause), and every frame carries the epoch it arrived under (stamped before its async
 * decode), so audio decoded for the old turn never plays. The player's generation (bumped by `flush()`) is
 * read at the synchronous enqueue, after that check.
 *
 * Results. The bridge answers the model's `delegate_to_hermes` call at once and sends the real result later
 * as a fenced text turn, only while the model is idle and the user has been quiet. Queued results are
 * pumped after every event of a frame ran, never from inside an event. `think()` and `speak()` are silent.
 * The user counts as speaking from transcripts and from mic energy (`SPEECH_RMS_THRESHOLD`), not from the
 * mere presence of mic frames.
 *
 * Paused lifecycle. A suspended/interrupted context or a muted/ended track pauses without killing the
 * session: ONE `audioStreamEnd`, incoming audio dropped, playback flushed, result delivery deferred.
 *
 * Half-duplex echo gate. Without speaker barge-in (the default on touch devices) mic frames are dropped
 * while the reply plays and for a tail after `audibleEnd` (`uplink.ts`), which survives a flush.
 *
 * Why no `contextUpdate`. The server locks the setup and nothing in the client has context the model
 * lacks that is worth the cost of a mid-conversation update, so it is never sent.
 */

const TOKEN_PATH = '/api/audio/voice-live/gemini/token'
const TOKEN_TIMEOUT_MS = 30_000
const TICK_MS = 100

const AUDIO_CLOSED = 'The browser closed live audio. Press the voice button again to start a new conversation.'

export interface GeminiLiveDeps {
  /** Audio primed inside the click (iOS needs the unlock and microphone request in the gesture). */
  primed?: PrimedLiveAudio | null
  /** Whether the user's voice may interrupt a reply played on the speaker; off ⇒ half-duplex echo gate. */
  speakerBargeIn?: boolean
  WebSocketCtor?: typeof WebSocket
  setupTimeoutMs?: number
  now?: () => number
}

type EventOf<K extends GeminiServerEvent['type']> = Extract<GeminiServerEvent, { type: K }>

type EventHandlers = {
  [K in GeminiServerEvent['type']]: (event: EventOf<K>, socket: GeminiSocket, frame: FrameIngress) => void
}

/** Events that mean something on a socket that is not (yet) the serving one. */
const SOCKET_AGNOSTIC_EVENTS: ReadonlySet<GeminiServerEvent['type']> = new Set<GeminiServerEvent['type']>([
  'resumptionUpdate',
  'setupComplete'
])

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback
}

function seedTurns(history: LiveHistoryMessage[]): Array<{ role: 'assistant' | 'user'; text: string }> {
  const turns: Array<{ role: 'assistant' | 'user'; text: string }> = []

  for (const message of history) {
    if (message.role !== 'developer') {
      turns.push({ role: message.role, text: message.content.map(part => part.text).join(' ') })
    }
  }

  return turns
}

export class GeminiLiveSession implements LiveVoiceTransport {
  /** Gemini has no commentary channel: the hook delivers ONE result when the Hermes turn settles. */
  readonly streamsReplies = false

  private readonly handlers: VoiceLiveHandlers
  private readonly owner: null | OwnerScope
  private readonly deps: GeminiLiveDeps
  private readonly now: () => number
  private readonly turnState: GeminiTurnState
  private readonly uplink: GeminiUplink
  private readonly pacer: LiveTranscriptPublishPacer
  private readonly bridge: GeminiDelegationBridge
  private readonly conn: SessionConnection
  private readonly audio: SessionAudio
  private readonly frames: FrameChain
  private readonly reply: ReplyOutput
  private readonly eventHandlers: EventHandlers

  private ticker: null | number = null
  private seed: Array<{ role: 'assistant' | 'user'; text: string }> = []
  /** Bumped by every local silence (manual Interrupt, pause): frames stamped earlier must not play. */
  private localEpoch = 0
  private lastMicSpeechAt = Number.NEGATIVE_INFINITY
  private speakerBargeIn: boolean
  private muted = false
  private paused = false
  private started = false
  private finished = false

  constructor(handlers: VoiceLiveHandlers, owner: null | OwnerScope = null, deps: GeminiLiveDeps = {}) {
    this.handlers = handlers
    this.owner = owner
    this.deps = deps
    this.now = deps.now ?? (() => performance.now())
    this.speakerBargeIn = deps.speakerBargeIn ?? false

    this.audio = new SessionAudio({
      muted: () => this.muted,
      onFrame: frame => this.onCaptureFrame(frame),
      onLost: () => !this.finished && this.fail(AUDIO_CLOSED, 'audio_closed'),
      onNeedsResume: needed => this.handlers.onNeedsResume?.(needed),
      onPause: () => this.enterPaused(),
      onPlayingChange: () => this.reply.refresh(),
      onReconnect: () => this.reconnect(),
      onResumed: () => this.leavePaused(),
      socketOpen: () => this.conn.current?.open ?? false
    })

    this.frames = new FrameChain({
      dispatch: (socket, event, frame) => this.dispatch(socket, event, frame),
      epoch: () => this.localEpoch,
      finished: () => this.finished,
      frameDone: () => this.bridge.pump(),
      onError: message => this.handlers.onError(message, false)
    })

    this.turnState = new GeminiTurnState({
      now: this.now,
      onActiveChange: () => this.reply.refresh(),
      onWorkingChange: working => this.handlers.onModelBusy?.(working)
    })

    this.reply = new ReplyOutput(
      {
        endTranscriptSegment: () => this.pacer.endTurn(),
        noteModelOutput: () => this.bridge.noteModelOutput(),
        onSpeakingChange: speaking => this.handlers.onSpeakingChange?.(speaking),
        player: () => this.audio.player
      },
      this.turnState,
      this.now
    )

    this.uplink = new GeminiUplink(this.now)

    this.pacer = new LiveTranscriptPublishPacer({
      clearTimer: id => window.clearTimeout(id),
      now: this.now,
      publish: fragment => this.handlers.onTranscript?.(fragment),
      setTimer: (fn, ms) => window.setTimeout(fn, ms)
    })

    this.bridge = new GeminiDelegationBridge({
      canDeliver: () => this.canDeliver(),
      clearTimer: id => window.clearTimeout(id),
      now: this.now,
      onDelegation: (callId, context, request) => this.submitDelegation(callId, context, request),
      sendControl: message => this.sendControl(message),
      setTimer: (fn, ms) => window.setTimeout(fn, ms),
      socketGeneration: () => this.conn.generation,
      transcripts: () => this.pacer.lines()
    })

    this.conn = new SessionConnection(this.connectionHost(), {
      WebSocketCtor: deps.WebSocketCtor,
      setupTimeoutMs: deps.setupTimeoutMs
    })

    this.eventHandlers = {
      audio: (event, _socket, frame) => this.onAudio(event, frame),
      goAway: (_event, socket) => this.conn.onGoAway(socket),
      inputTranscript: (event, _socket, frame) => this.onInputTranscript(event.text, frame),
      interactionStatus: event => this.onInteractionStatus(event.status),
      interrupted: (_event, _socket, frame) => this.onInterrupted(frame),
      outputTranscript: (event, _socket, frame) => this.onOutputTranscript(event.text, frame),
      resumptionUpdate: (event, socket) => this.conn.onResumptionUpdate(socket, event.newHandle, event.resumable),
      setupComplete: (_event, socket) => this.conn.onSetupComplete(socket),
      toolCall: event => this.bridge.onToolCall(event.calls),
      toolCallCancellation: event => this.bridge.withdraw(event.ids),
      turnComplete: () => this.onTurnComplete()
    }
  }

  get activeDelegationId(): null | string {
    return this.bridge.activeCallId
  }

  async start(history: LiveHistoryMessage[]): Promise<void> {
    if (this.started) {
      throw new Error('Gemini Live session already started')
    }

    this.started = true
    this.seed = seedTurns(history)

    try {
      await this.bringUp(history)
    } catch (error) {
      // Silent teardown: `start` rejecting is the caller's signal, `onClosed` is for an established session.
      this.shutdown()
      throw error
    }
  }

  close(): void {
    this.finish('close_requested')
  }

  setMuted(muted: boolean): void {
    this.muted = muted
    this.audio.setMuted(muted)

    // The server's voice detector must not wait for speech that will never come.
    if (muted) {
      this.trySendControl(audioStreamEndMessage())
    } else {
      this.bridge.pump()
    }
  }

  /** Progress stays in the app's UI; streaming it into the model would make it talk over the answer. */
  think(): void {}

  speak(): void {}

  acceptDelegation(delegationId: string, accepted: boolean): void {
    this.bridge.accept(delegationId, accepted)
  }

  beginDelegation(delegationId: string): LiveTranscriptFragment[] {
    return this.bridge.beginSubmit(delegationId)
  }

  deliverResult(delegationId: string, text: string): void {
    this.bridge.deliver(delegationId, text)
  }

  /** The user is done: close the utterance for the server and silence whatever is still playing. */
  stopTurn(): void {
    try {
      this.sendControl(audioStreamEndMessage())
    } finally {
      // Local silence must not depend on the control send succeeding.
      this.interrupt()
    }
  }

  /** Manual Interrupt: stop the local reply now; only an active turn is suppressed (see `turn-state.ts`). */
  interrupt(): void {
    if (this.finished) {
      return
    }

    this.turnState.interrupt()
    this.silenceLocally()
  }

  setSpeakerBargeIn(allowed: boolean): void {
    this.speakerBargeIn = allowed
  }

  /** Tap-to-resume. */
  resume(): void {
    void this.audio.resumeFromGesture().catch(error => {
      this.handlers.onError(errorMessage(error, 'Could not resume live audio'), false)
    })
  }

  private async bringUp(history: LiveHistoryMessage[]): Promise<void> {
    this.audio.claim(this.deps.primed)

    const token = await this.mintToken({ history })

    this.assertOpen()
    await this.conn.open(token)
    this.assertOpen()
    this.ticker = window.setInterval(() => this.tick(), TICK_MS)

    await this.audio.startCapture()
    this.assertOpen()
  }

  private assertOpen(): void {
    if (this.finished) {
      throw new Error('The Gemini Live session was closed before it started')
    }
  }

  private async mintToken(body: TokenRequest): Promise<GeminiLiveTokenResponse> {
    const raw = await hermesApi<unknown>({
      ...ownerScoped(this.owner ?? undefined),
      body,
      method: 'POST',
      path: TOKEN_PATH,
      timeoutMs: TOKEN_TIMEOUT_MS
    })

    return parseTokenResponse(raw)
  }

  private connectionHost(): ConnectionHost {
    return {
      beforeSwap: () => this.bridge.withdrawAll(),
      fail: (message, reason) => this.fail(message, reason),
      finish: reason => this.finish(reason),
      finished: () => this.finished,
      freshHistory: () => this.freshHistory(),
      mint: body => this.mintToken(body),
      onMessage: (socket, data) => this.frames.enqueue(socket, data),
      // No pump here: the frame's co-framed audio and transcripts still have to run (`frameDone` pumps).
      onServing: () => {
        this.turnState.onSetupComplete()
        this.reply.endSegment()
      }
    }
  }

  // --- uplink -------------------------------------------------------------

  private sendControl(message: string): boolean {
    return this.uplink.sendControl(this.conn.readyWire(), message)
  }

  /** Best-effort control write: a throwing socket must not abort the local pause/mute that follows it. */
  private trySendControl(message: string): boolean {
    try {
      return this.sendControl(message)
    } catch {
      return false
    }
  }

  private onCaptureFrame(frame: ArrayBuffer): void {
    const { context, player } = this.audio

    if (!context || !player) {
      return
    }

    const ctx: UplinkAudioContext = {
      audioTimeSec: context.currentTime,
      muted: this.muted,
      outputLatencySec: context.outputLatency || context.baseLatency || 0,
      paused: this.paused,
      // `audibleEnd`, not `scheduledEnd`: it survives a flush, so the echo tail still covers an Interrupt.
      playbackEndSec: player.audibleEnd,
      playerPlaying: player.isPlaying,
      speakerBargeIn: this.speakerBargeIn
    }

    // Live input outside the echo gate counts as speech even when backpressure shed it: the user is still
    // talking, so a result must not interrupt them.
    const sent = this.uplink.sendAudio(this.conn.readyWire(), frame, ctx)

    if (sent !== 'dropped' && pcm16Rms(frame) > SPEECH_RMS_THRESHOLD) {
      this.lastMicSpeechAt = this.now()
    }
  }

  // --- lifecycle ----------------------------------------------------------

  private enterPaused(): void {
    if (this.paused || this.finished) {
      return
    }

    this.paused = true
    this.trySendControl(audioStreamEndMessage())
    // The rest of the reply is dropped while paused, so the turn is over for the state machine too.
    this.turnState.onInterrupted()
    this.silenceLocally()
    this.handlers.onPausedChange?.(true)
  }

  private leavePaused(): void {
    if (!this.paused) {
      return
    }

    this.paused = false
    // A frame received while paused may still be decoding: it must not play now that playback is back.
    this.localEpoch += 1
    this.handlers.onPausedChange?.(false)
    this.bridge.pump()
  }

  private reconnect(): void {
    if (!this.finished) {
      this.conn.reconnect()
    }
  }

  // --- sockets ------------------------------------------------------------

  private dispatch(socket: GeminiSocket, event: GeminiServerEvent, frame: FrameIngress): void {
    if (socket.dead || (!SOCKET_AGNOSTIC_EVENTS.has(event.type) && !this.conn.serves(socket))) {
      return
    }

    // The table is keyed by event type, so each handler only ever sees its own event; TypeScript cannot
    // correlate the two through a union key.
    const handler = this.eventHandlers[event.type] as (
      event: GeminiServerEvent,
      socket: GeminiSocket,
      frame: FrameIngress
    ) => void

    handler(event, socket, frame)
  }

  /** The conversation so far, newest within the backend's bounds, to seed a connection with no handle. */
  private freshHistory(): LiveHistoryMessage[] {
    const spoken = this.pacer.lines().map(line => ({ role: line.speaker, text: line.text }))

    return toLiveHistory([...this.seed, ...spoken])
  }

  // --- model events -------------------------------------------------------

  /** Hands the model's request to the owner; an owner that fails (throws or rejects) refuses the call. */
  private submitDelegation(callId: string, context: LiveTranscriptFragment[], request: string): void {
    const outcome: unknown = this.handlers.onDelegation(callId, context, request)

    void Promise.resolve(outcome).catch(() => this.bridge.accept(callId, false))
  }

  private onAudio(event: EventOf<'audio'>, frame: FrameIngress): void {
    // A frame stamped before a local silence (manual Interrupt, pause) is pre-interrupt audio.
    if (!this.paused && !frame.audioDropped && frame.epoch === this.localEpoch) {
      this.reply.play(event.data, event.rate)
    }
  }

  private onInterrupted(frame: FrameIngress): void {
    frame.audioDropped = true
    this.turnState.onInterrupted()
    this.reply.silence()
  }

  private onInteractionStatus(status: EventOf<'interactionStatus'>['status']): void {
    this.turnState.onInteractionStatus(status)
    this.reply.refresh()
  }

  private onTurnComplete(): void {
    this.turnState.onTurnComplete()

    // A paused reply ends its audio segment too: the work is still running and the reply resumes later.
    this.reply.endSegment()
    this.pacer.endTurn()
    this.reply.refresh()
  }

  private onInputTranscript(text: string, frame: FrameIngress): void {
    // Input decoded from before a local silence (a delayed pre-Interrupt Blob, or while paused) is not
    // fresh speech: it must not lift the suppression that keeps the interrupted reply's residue out.
    if (this.paused || frame.epoch !== this.localEpoch) {
      return
    }

    // A mixed frame must not clear suppression on its input and then let its stale output text through.
    if (this.turnState.suppressing) {
      frame.audioDropped = true
    }

    this.turnState.onUserTranscript()
    this.pacer.push('user', text)
  }

  private onOutputTranscript(text: string, frame: FrameIngress): void {
    // Same gate as audio: text of a reply the user paused or interrupted must not publish or mark the model Speaking.
    if (this.paused || frame.audioDropped || frame.epoch !== this.localEpoch || this.turnState.suppressing) {
      return
    }

    this.turnState.onOutputTranscript()
    this.bridge.noteModelOutput()
    this.pacer.push('assistant', text)
    this.reply.refresh()
  }

  /** A silence the socket did not ask for: frames already received but not yet processed must not play. */
  private silenceLocally(): void {
    this.localEpoch += 1
    this.reply.silence()
  }

  // --- state --------------------------------------------------------------

  private canDeliver(): boolean {
    return (
      Boolean(this.conn.current?.ready) &&
      !this.paused &&
      !this.muted &&
      this.turnState.idle(this.reply.playing) &&
      this.now() - this.lastMicSpeechAt >= RESULT_USER_QUIET_MS
    )
  }

  private tick(): void {
    this.turnState.tick()
    this.bridge.pump()
    this.reply.refresh()

    if (this.uplink.controlStalled(this.conn.readyWire())) {
      // The socket is accepting nothing: only a new one (resumed from the handle) gets control traffic through.
      this.conn.replaceStalled()
    }
  }

  // --- end ----------------------------------------------------------------

  private fail(message: string, reason: string): void {
    this.handlers.onError(message, true)
    this.finish(reason)
  }

  private finish(reason: string): void {
    if (this.shutdown()) {
      this.handlers.onClosed(reason, null)
    }
  }

  /** False when already shut down. Idempotent so every exit path may call it. */
  private shutdown(): boolean {
    if (this.finished) {
      return false
    }

    this.finished = true

    if (this.ticker !== null) {
      window.clearInterval(this.ticker)
      this.ticker = null
    }

    this.pacer.flush()
    this.pacer.dispose()
    this.bridge.dispose()
    this.audio.dispose()
    this.conn.close()
    this.reply.stop()

    return true
  }
}
