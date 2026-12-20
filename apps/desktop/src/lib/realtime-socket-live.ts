import { openGatewaySocket } from '@/api/canonical-protocol'
import type { OwnerScope } from '@/api/client'

import { base64FromBytes, float32ToPcm16 } from './live-pcm'
import { openRealtimeMic, type RealtimeMic } from './realtime-socket-mic'
import { RealtimePlayback } from './realtime-socket-playback'
import { CompletedToolCalls, type FunctionCallItem, parseArgs, TOOL_ACTIONS } from './realtime-socket-tool-calls'
import { ResponseTurns, type TurnKind } from './realtime-socket-turns'
import {
  closeReason,
  pluginSocketVendor,
  REALTIME_SOCKET_VENDORS,
  type RealtimeSocketEngine,
  type RealtimeSocketVendor
} from './realtime-socket-vendors'
import { resolveSiblingWsUrl } from './sibling-ws-url'
import {
  chunkForCommentary,
  isPluginLiveMode,
  type LiveHistoryMessage,
  type LiveTranscriptFragment,
  parseAuthFallback,
  type PluginLiveMode,
  progressInstruction,
  transcriptWindow,
  type VoiceLiveHandlers,
  type VoiceLiveTransport,
  wrapUpInstruction
} from './voice-live'
import { pluginVoiceName } from './voice-live-copy'
import { takeLiveGrant } from './voice-live-grant'

/**
 * The OpenAI-Realtime-shaped WebSocket engines as the voice of Hermes: Grok
 * Voice (xAI) and ElevenLabs Realtime, one transport and one row per vendor.
 *
 * The gateway mints a short-lived client secret and builds the
 * `session.update` (persona, the shared ask/steer/cancel hand-off tools, VAD,
 * audio formats) — `speech/voice/grok_live.py` / `elevenlabs_live.py`, via
 * `voice-live-grant.ts` so a prewarmed grant is used when there is one. This
 * module owns the transport: the WebSocket (the token rides the subprotocol:
 * browsers cannot set upgrade headers), PCM16 mic frames, 24 kHz PCM16
 * playback with barge-in truncation, transcripts, and completed tool calls
 * turned into Hermes delegations.
 *
 * Hermes' streamed reply is spoken sentence by sentence, one response at a
 * time. xAI takes the exact text as a `force_message` (no second model pass).
 * ElevenLabs has no such item, so each sentence goes to the model as
 * `<system>`-tagged user text asking it to say the line word for word.
 * Grok salvaged from #163685 (Jaaneek) and #111940 (pswong661-eng).
 *
 * Collaborators, one job each: `realtime-socket-vendors.ts` (the per-vendor
 * wire rows), `realtime-socket-turns.ts` (who may speak next: one response at
 * a time, the user's answer first), `realtime-socket-playback.ts` (playback
 * and how much of each item was heard) and `realtime-socket-tool-calls.ts`
 * (only completed calls run).
 */

interface RealtimeGrant extends Record<string, unknown> {
  auth_fallback?: unknown
  greeting?: string
  session_update?: Record<string, unknown>
  token?: string
  transport?: string
  url?: string
}

interface RealtimeServerEvent {
  type?: string
  delta?: string
  audio?: string
  transcript?: string
  status?: string
  name?: string
  call_id?: string
  arguments?: unknown
  error?: unknown
  message?: unknown
  item_id?: string
  content_index?: number
  response_id?: string
  item?: FunctionCallItem
  response?: { id?: string; status?: string; output?: FunctionCallItem[] }
}

const PENDING_FRAME_LIMIT = 50
const CONNECT_TIMEOUT_MS = 15_000
const WS_OPEN = 1
/** A tool-call response whose transcript has fewer words than this did not acknowledge the hand-off. */
const SPOKEN_ACK_MIN_WORDS = 2
/** The voice silenced for talk-over comes back if the server's VAD has not called it speech by then. */
const TALK_OVER_CONFIRM_MS = 1_500
/** Assistant items whose transcript is kept for a barge-in cut (one reply each, newest last). */
const SPOKEN_ITEMS_KEPT = 8
/** Output audio: 24 kHz mono PCM16. */
const OUTPUT_BYTES_PER_MS = 48

/** Milliseconds of audio in one base64 PCM16 chunk. */
function pcm16Ms(b64: string): number {
  const padding = b64.endsWith('==') ? 2 : b64.endsWith('=') ? 1 : 0

  return ((b64.length * 3) / 4 - padding) / OUTPUT_BYTES_PER_MS
}

/**
 * The words of a reply the user heard before cutting it off: its transcript arrives ahead of the
 * audio, so the share of it said is the share of its audio played, back to the last whole word.
 */
export function heardPrefix(text: string, heardMs: number, audioMs: number): string {
  if (audioMs <= 0 || heardMs >= audioMs) {
    return text
  }

  const share = Math.max(0, heardMs) / audioMs
  const cut = text.slice(0, Math.floor(text.length * share))
  // Back to the last whole word; text written without spaces (Chinese, Japanese) keeps its characters.
  const whole = /\s/.test(text.charAt(cut.length)) || !/\s/.test(text) ? cut : cut.replace(/\S*$/, '')

  return whole.trim()
}

function errorText(event: RealtimeServerEvent, label: string): string {
  const detail = event.error ?? event.message ?? `${label} error`

  if (typeof detail === 'string') {
    return detail
  }

  const message = (detail as { message?: unknown }).message

  return typeof message === 'string' ? message : JSON.stringify(detail)
}

export class RealtimeSocketLiveSession implements VoiceLiveTransport {
  private readonly engine: RealtimeSocketEngine | PluginLiveMode
  private readonly vendor: RealtimeSocketVendor
  private readonly handlers: VoiceLiveHandlers
  private readonly owner: null | OwnerScope
  private socket: null | WebSocket = null
  private finalized = false
  private configured = false
  private muted = false
  private startedAt = 0
  private greeting = ''
  private transcript: LiveTranscriptFragment[] = []
  private pendingFrames: string[] = []
  private mic: null | RealtimeMic = null
  /** The user spoke and their words have not transcribed yet (a tool call now would precede them). */
  private userWordsPending = false
  private talkOverTimer: number | undefined = undefined
  private abortHandshake: (() => void) | null = null
  private keepAliveTimer: number | undefined = undefined
  private lastSentAt = 0
  private readonly playback: RealtimePlayback
  private readonly turns: ResponseTurns
  private readonly toolCalls = new CompletedToolCalls(call => this.onToolCall(call))
  /** When the user's current turn began (VAD), so their words order before the reply to them. */
  private userSpeechAt = 0
  /** The newest assistant items' transcript and received audio, to trim a cut-off one to what played. */
  private readonly spokenItems = new Map<string, { audioMs: number; text: string }>()
  sessionId: null | string = null
  activeDelegationId: null | string = null

  constructor(
    engine: RealtimeSocketEngine | PluginLiveMode,
    handlers: VoiceLiveHandlers,
    owner: null | OwnerScope = null
  ) {
    this.engine = engine
    this.vendor = isPluginLiveMode(engine)
      ? pluginSocketVendor(pluginVoiceName(engine))
      : REALTIME_SOCKET_VENDORS[engine]
    this.handlers = handlers
    this.owner = owner
    this.playback = new RealtimePlayback(speaking => this.handlers.onSpeakingChange?.(speaking))
    this.turns = new ResponseTurns({
      create: () => this.send({ type: 'response.create' }),
      say: text => {
        for (const event of this.vendor.sayEvents(text)) {
          this.send(event)
        }
      }
    })
  }

  get connected(): boolean {
    return this.configured && this.socket?.readyState === WS_OPEN
  }

  contextWindow(): LiveTranscriptFragment[] {
    return transcriptWindow(this.transcript)
  }

  async start(history: LiveHistoryMessage[]): Promise<void> {
    if (this.socket || this.startedAt) {
      throw new Error(`${this.vendor.label} session already started`)
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new DOMException('Microphone capture is unavailable here', 'NotSupportedError')
    }

    this.startedAt = Date.now()
    // Mint (or take the prewarmed grant) while the mic opens.
    const grant = takeLiveGrant<RealtimeGrant>(this.engine, this.owner, history)
    grant.catch(() => undefined)

    try {
      this.mic = await openRealtimeMic(this.vendor.inputSampleRate, {
        onFrame: frame => this.emitFrame(frame),
        onTalkOver: () => this.onTalkOver(),
        voicePlaying: () => this.playback.active
      })
      const minted = await grant

      // Ended while the mic or the mint was pending: dial nothing.
      if (this.finalized) {
        this.teardown()

        return
      }

      this.handlers.onMicStream?.(this.mic.stream)

      this.greeting = typeof minted.greeting === 'string' ? minted.greeting.trim() : ''
      this.sessionId = `${this.engine}_${this.startedAt}`
      const fallback = parseAuthFallback(minted.auth_fallback)

      if (fallback) {
        this.handlers.onAuthFallback?.(fallback)
      }

      if (isPluginLiveMode(this.engine)) {
        if (minted.transport !== 'realtime-v1' || minted.engine !== this.engine) {
          throw new Error('Unsupported voice plugin transport')
        }

        const url = new URL(await resolveSiblingWsUrl(this.owner ?? {}, '/api/audio/voice-live-stream'))

        if (this.owner?.profile && !url.searchParams.has('profile')) {
          url.searchParams.set('profile', this.owner.profile)
        }

        if (!this.finalized) {
          await this.openSocket(openGatewaySocket(url.toString()), { engine: this.engine, history }, true)
        }

        return
      }

      if (!minted.token || !minted.url || !minted.session_update) {
        throw new Error(`${this.vendor.label} session creation failed`)
      }

      await this.openSocket(new WebSocket(minted.url, this.vendor.protocols(minted.token)), minted.session_update)
    } catch (error) {
      this.teardown()

      // A hangup mid-handshake already reported the close; its handshake error is noise.
      if (this.finalized) {
        return
      }

      throw error
    }
  }

  private openSocket(socket: WebSocket, sessionUpdate: Record<string, unknown>, waitForSetup = false): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      this.socket = socket
      let opened = false

      const timer = globalThis.setTimeout(() => {
        if (!opened) {
          reject(new Error(`${this.vendor.label} did not answer the call in time.`))
        }
      }, CONNECT_TIMEOUT_MS)

      // teardown() detaches onclose, so a hangup mid-handshake settles the open here.
      this.abortHandshake = () => {
        globalThis.clearTimeout(timer)
        reject(new Error(`${this.vendor.label} call closed while connecting.`))
      }

      const ready = () => {
        opened = true
        this.abortHandshake = null
        globalThis.clearTimeout(timer)
        this.startKeepAlive()

        for (const frame of this.pendingFrames) {
          this.send({ audio: frame, type: 'input_audio_buffer.append' })
        }

        this.pendingFrames = []
        resolve()
      }
      // A plugin socket opening means only that we reached Hermes. Hold mic frames until the
      // upstream server has accepted our audio format, policy and delegation tools.
      socket.onmessage = event => {
        this.handleRaw(event.data)
        if (waitForSetup && !opened && this.configured) {
          ready()
        }
      }
      socket.onopen = () => {
        this.send(sessionUpdate)
        if (!waitForSetup) {
          ready()
        }
      }
      socket.onerror = () => {
        if (!opened) {
          globalThis.clearTimeout(timer)
          reject(new Error(`Could not connect to ${this.vendor.label}.`))
        }
      }
      socket.onclose = event => {
        globalThis.clearTimeout(timer)

        if (!opened) {
          reject(new Error(event.reason || `${this.vendor.label} closed the call during setup.`))

          return
        }

        this.finish(closeReason(event.code ?? 0, Date.now() - this.startedAt, this.vendor.sessionLimitMs))
      }
    })
  }

  private send(payload: Record<string, unknown>): boolean {
    if (!this.socket || this.socket.readyState !== WS_OPEN) {
      return false
    }

    this.socket.send(JSON.stringify(payload))
    this.lastSentAt = Date.now()

    return true
  }

  /** A muted or silent call sends nothing; a vendor that closes an idle socket gets an empty
   *  append (no audio) once nothing else went out for `keepAliveMs`. */
  private startKeepAlive(): void {
    const after = this.vendor.keepAliveMs

    if (after === null) {
      return
    }

    window.clearInterval(this.keepAliveTimer)
    this.keepAliveTimer = window.setInterval(() => {
      if (Date.now() - this.lastSentAt >= after) {
        this.send({ audio: '', type: 'input_audio_buffer.append' })
      }
    }, 5_000)
  }

  // ── Server events ─────────────────────────────────────────────────────────

  private readonly eventHandlers: Readonly<Record<string, (event: RealtimeServerEvent) => void>> = {
    'conversation.item.input_audio_transcription.completed': event => this.onUserTranscript(event),
    // xAI's cumulative live hypothesis (grok-transcribe); display only, the `completed` text is the words.
    'conversation.item.input_audio_transcription.updated': event => {
      if (typeof event.transcript === 'string') {
        this.handlers.onUserHearing?.(event.transcript)
      }
    },
    error: event => this.handlers.onError(errorText(event, this.vendor.label), false),
    'input_audio_buffer.speech_started': () => this.onUserSpeechStarted(),
    'input_audio_buffer.speech_stopped': () => this.onUserSpeechStopped(),
    'response.audio.delta': event => this.onAudio(event),
    'response.audio_transcript.delta': event => this.onAssistantTranscript(event),
    'response.created': event => this.turns.responseCreated(String(event.response?.id ?? '')),
    'response.done': event => this.onResponseDone(event),
    'response.function_call_arguments.done': event =>
      this.toolCalls.argumentsDone(event, String(event.response_id ?? '')),
    'response.output_item.done': event => this.toolCalls.itemDone(event.item),
    'response.output_audio.delta': event => this.onAudio(event),
    'response.output_audio_transcript.delta': event => this.onAssistantTranscript(event),
    'session.updated': () => this.onConfigured()
  }

  private handleRaw(data: unknown): void {
    if (typeof data !== 'string') {
      return
    }

    let event: RealtimeServerEvent

    try {
      event = JSON.parse(data) as RealtimeServerEvent
    } catch {
      return
    }

    const type = event?.type

    if (typeof type === 'string' && Object.hasOwn(this.eventHandlers, type)) {
      this.eventHandlers[type]?.(event)
    }
  }

  private onConfigured(): void {
    if (this.configured) {
      return
    }

    this.configured = true

    if (this.greeting) {
      this.turns.speak(this.greeting)
    }
  }

  private onUserTranscript(event: RealtimeServerEvent): void {
    // Interim results repeat the same utterance; only the final one counts.
    if (event.status !== 'in_progress') {
      this.userWordsPending = false
      this.pushTranscript('user', event.transcript, {
        ...(event.item_id ? { item: event.item_id } : {}),
        startMs: this.userSpeechAt || Date.now()
      })
    }
  }

  /** Whether everything the user said is in `contextWindow()` (xAI transcribes before it answers). */
  userWordsSettled(): boolean {
    return !this.userWordsPending
  }

  private pushTranscript(
    speaker: 'assistant' | 'user',
    text: unknown,
    extra: Partial<Pick<LiveTranscriptFragment, 'item' | 'relayed' | 'startMs'>> = {}
  ): void {
    if (typeof text !== 'string' || !text) {
      return
    }

    const now = Date.now()
    const fragment: LiveTranscriptFragment = {
      endMs: now,
      speaker,
      startMs: now,
      ...extra,
      text: speaker === 'user' ? `${text} ` : text
    }
    this.transcript.push(fragment)

    if (this.transcript.length > 2_000) {
      this.transcript.splice(0, this.transcript.length - 1_500)
    }

    this.handlers.onTranscript?.(fragment)
  }

  private onAssistantTranscript(event: RealtimeServerEvent): void {
    const { delta, item_id: item } = event

    if (typeof delta === 'string') {
      this.turns.assistantTranscript(delta)

      if (item) {
        this.spokenItem(item).text += delta
      }
    }

    this.pushTranscript('assistant', delta, {
      ...(item ? { item } : {}),
      ...(this.turns.relayed(event.response_id) ? { relayed: true as const } : {})
    })
  }

  private spokenItem(item: string): { audioMs: number; text: string } {
    let spoken = this.spokenItems.get(item)

    if (!spoken) {
      spoken = { audioMs: 0, text: '' }
      this.spokenItems.set(item, spoken)

      for (const old of this.spokenItems.keys()) {
        if (this.spokenItems.size <= SPOKEN_ITEMS_KEPT) {
          break
        }

        this.spokenItems.delete(old)
      }
    }

    return spoken
  }

  private onResponseDone(event: RealtimeServerEvent): void {
    const responseId = String(event.response?.id ?? '')
    // Tool calls first: a hand-off's follow-up turn then queues behind this response's release.
    this.toolCalls.responseDone(responseId, String(event.response?.status ?? ''), event.response?.output)
    this.turns.responseDone(responseId)
  }

  /** Silence the voice the moment the mic hears the user over it; the server confirms (or not). */
  private onTalkOver(): void {
    if (this.playback.silence()) {
      window.clearTimeout(this.talkOverTimer)
      this.talkOverTimer = window.setTimeout(() => this.playback.unsilence(), TALK_OVER_CONFIRM_MS)
    }
  }

  private onUserSpeechStarted(): void {
    window.clearTimeout(this.talkOverTimer)
    this.userWordsPending = true
    this.userSpeechAt = Date.now()
    this.turns.userSpeechStarted()

    // The server cut its response: keep in the model's context, and in the captions, only what the
    // user heard.
    for (const cut of this.playback.cutAtHeard()) {
      this.send({ ...cut, type: 'conversation.item.truncate' })
      const spoken = this.spokenItems.get(cut.item_id)

      if (spoken) {
        this.handlers.onTranscriptCut?.(cut.item_id, heardPrefix(spoken.text, cut.audio_end_ms, spoken.audioMs))
      }
    }

    this.playback.flush()
    this.handlers.onUserSpeaking?.(true)
  }

  private onUserSpeechStopped(): void {
    this.turns.userSpeechStopped()
    this.handlers.onUserSpeaking?.(false)
  }

  private onToolCall(event: FunctionCallItem): void {
    const tool = TOOL_ACTIONS[String(event.name ?? '')]
    const callId = String(event.call_id ?? '')

    if (!callId) {
      return
    }

    if (!tool) {
      this.toolOutput(callId, { error: `Unknown tool: ${String(event.name)}` })

      return
    }

    const args = parseArgs(event.arguments)
    const raw = tool.argument ? args[tool.argument] : undefined
    const request = typeof raw === 'string' && raw.trim() ? raw.trim() : undefined
    const delegationId = tool.action === 'ask' ? callId : (this.activeDelegationId ?? callId)
    this.toolOutput(callId, { status: tool.status })

    if (tool.action === 'ask') {
      this.activeDelegationId = callId
    } else if (tool.action === 'cancel') {
      this.activeDelegationId = null
    }

    // The model often calls the tool without a word: give it a turn to restate the task ("I'll
    // grab the top three from Hacker News.") or confirm the change ("Going with 8pm."). One that
    // already said it gets no second turn: with nothing left to say, Grok narrated the tool's
    // status instead ("Steering toward one recommendation, just a moment.").
    if (this.turns.responseWords() < SPOKEN_ACK_MIN_WORDS) {
      this.turns.requestResponse()
    }

    this.handlers.onDelegation(delegationId, this.contextWindow(), {
      action: tool.action,
      ...(request ? { request } : {})
    })
  }

  private toolOutput(callId: string, output: Record<string, unknown>): void {
    this.send({
      item: { call_id: callId, output: JSON.stringify(output), type: 'function_call_output' },
      type: 'conversation.item.create'
    })
  }

  private systemNote(text: string): void {
    this.send(this.vendor.noteItem(text))
  }

  // ── Audio ─────────────────────────────────────────────────────────────────

  private emitFrame(frame: Float32Array): void {
    if (this.muted) {
      return
    }

    const pcm = float32ToPcm16(frame)
    const b64 = base64FromBytes(new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength))

    if (this.socket?.readyState === WS_OPEN && (!isPluginLiveMode(this.engine) || this.configured)) {
      this.send({ audio: b64, type: 'input_audio_buffer.append' })
    } else if (this.pendingFrames.length < PENDING_FRAME_LIMIT) {
      this.pendingFrames.push(b64)
    }
  }

  private onAudio(event: RealtimeServerEvent): void {
    const audio = event.delta ?? event.audio ?? ''

    if (event.item_id && audio) {
      this.spokenItem(event.item_id).audioMs += pcm16Ms(audio)
    }

    this.playback.play(audio, String(event.item_id ?? ''), Number(event.content_index ?? 0))
  }

  // ── VoiceLiveTransport ────────────────────────────────────────────────────

  /** Quiet progress for the model, so it can answer "what is it doing?". */
  think(_delegationId: null | string, content: string): void {
    const text = content.replace(/\s+/g, ' ').trim()

    if (text) {
      this.systemNote(`[Task status] ${text}`)
    }
  }

  /** Hermes' reply, spoken word for word as it streams. */
  speak(_delegationId: null | string, content: string): void {
    for (const chunk of chunkForCommentary(content)) {
      this.turns.speak(chunk, true)
    }
  }

  dropQueuedSpeech(): void {
    this.turns.dropRelayed()
  }

  progress(_delegationId: null | string, note: null | string): void {
    this.ask(progressInstruction(note), 'progress')
  }

  /** The close of a long answer, in the voice's words but restating Hermes' answer. */
  wrapUp(_delegationId: null | string, fullAnswer: string, remainingItems: number): void {
    this.ask(wrapUpInstruction(fullAnswer, remainingItems), 'close')
  }

  /** Steer the voice to answer now (e.g. "Respond now to what they said."). */
  instruct(content: string): void {
    this.ask(content, 'nudge')
  }

  /** A system note the voice answers in a turn of `kind`. */
  private ask(content: string, kind: TurnKind): void {
    const text = content.replace(/\s+/g, ' ').trim()

    if (text) {
      this.turns.requestResponse(kind, () => this.systemNote(`[System] ${text}`))
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted
    if (muted) {
      this.pendingFrames = []
    }

    this.mic?.setMuted(muted)
  }

  close(): void {
    this.finish('close_requested')
  }

  private teardown(): void {
    this.turns.dispose()
    window.clearInterval(this.keepAliveTimer)
    window.clearTimeout(this.talkOverTimer)
    this.playback.close()

    this.mic?.close()
    this.mic = null
    this.pendingFrames = []
    const abortHandshake = this.abortHandshake
    this.abortHandshake = null
    abortHandshake?.()
    const socket = this.socket
    this.socket = null

    if (socket) {
      socket.onmessage = null
      socket.onopen = null
      socket.onclose = null

      try {
        socket.close(1000, 'closed')
      } catch {
        // already closed
      }
    }
  }

  private finish(reason: string): void {
    if (this.finalized) {
      return
    }

    this.finalized = true
    this.teardown()
    this.handlers.onClosed(reason, this.startedAt ? (Date.now() - this.startedAt) / 1_000 : null)
  }
}
