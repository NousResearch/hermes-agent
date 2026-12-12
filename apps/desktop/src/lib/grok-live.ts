import type { OwnerScope } from '@/api/client'

import { base64FromBytes, bytesFromBase64, float32ToPcm16, resampleLinear } from './live-pcm'
import {
  chunkForCommentary,
  type LiveHistoryMessage,
  type LiveTranscriptFragment,
  parseAuthFallback,
  progressInstruction,
  transcriptWindow,
  type VoiceLiveDelegationOptions,
  type VoiceLiveHandlers,
  type VoiceLiveTransport,
  wrapUpInstruction
} from './voice-live'
import { takeLiveGrant } from './voice-live-grant'

/**
 * Grok Voice: xAI's realtime speech-to-speech model as the voice of Hermes.
 *
 * The gateway mints a short-lived client secret and builds the
 * `session.update` (persona, the shared ask/steer/cancel hand-off tools, VAD,
 * audio formats) — `speech/voice/grok_live.py`, via `voice-live-grant.ts` so a
 * prewarmed grant is used when there is one. This module owns the transport:
 * the WebSocket (the token rides the subprotocol: browsers cannot set upgrade
 * headers), 16 kHz PCM16 mic frames, 24 kHz PCM16 playback with barge-in
 * flush, transcripts, and tool calls turned into Hermes delegations.
 *
 * Hermes' streamed reply is spoken with `force_message` — the exact text, no
 * second model pass — so the first sentence plays as soon as it lands.
 * Salvaged from #163685 (Jaaneek) and #111940 (pswong661-eng).
 */

interface GrokGrant extends Record<string, unknown> {
  auth_fallback?: unknown
  greeting?: string
  session_update?: Record<string, unknown>
  token?: string
  url?: string
}

interface FunctionCallItem {
  type?: string
  status?: string
  name?: string
  call_id?: string
  arguments?: unknown
}

interface GrokServerEvent {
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

const INPUT_SAMPLE_RATE = 16_000
const OUTPUT_SAMPLE_RATE = 24_000
/** ~100 ms per append (xAI guidance). */
const MIC_FRAME_SAMPLES = 1_600
const PENDING_FRAME_LIMIT = 50
const CONNECT_TIMEOUT_MS = 15_000
const WS_OPEN = 1
/** A tool-call response whose transcript has fewer words than this did not acknowledge the hand-off. */
const SPOKEN_ACK_MIN_WORDS = 2
// A response we asked for that the server never acknowledges (dropped) must not hold the slot.
const RESPONSE_ACK_MS = 2_500
// After the user stops talking the server answers them first; deferred work waits this long for it.
const USER_TURN_SETTLE_MS = 1_500

/** An assistant audio item as scheduled for playback: each chunk's start (play-context seconds) and length. */
interface ScheduledItem {
  id: string
  contentIndex: number
  chunks: Array<{ at: number; duration: number }>
}

/** Milliseconds of `item` heard by `now`: gaps between chunks (an underrun) are not audio. */
function heardMs(item: ScheduledItem, now: number): number {
  const seconds = item.chunks.reduce((sum, chunk) => sum + Math.min(Math.max(0, now - chunk.at), chunk.duration), 0)

  return Math.round(seconds * 1_000)
}

function itemEnd(item: ScheduledItem): number {
  const last = item.chunks.at(-1)

  return last ? last.at + last.duration : 0
}

type ToolAction = NonNullable<VoiceLiveDelegationOptions['action']>

const TOOL_ACTIONS: Record<string, { action: ToolAction; argument: null | string; status: string }> = {
  ask_hermes: { action: 'ask', argument: 'request', status: 'working' },
  cancel_hermes: { action: 'cancel', argument: null, status: 'cancelled' },
  steer_hermes: { action: 'steer', argument: 'message', status: 'steered' }
}

function parseArgs(raw: unknown): Record<string, unknown> {
  if (raw && typeof raw === 'object') {
    return raw as Record<string, unknown>
  }

  try {
    const parsed: unknown = JSON.parse(String(raw ?? '{}'))

    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}

/**
 * Which function calls may run: only those whose item finished `completed`. A call in a response the
 * user interrupted ends `cancelled`/`incomplete` and must not start work. The completed item arrives as
 * `response.output_item.done`; the response's own terminal status settles calls known only from
 * `response.function_call_arguments.done`. Each call id runs at most once.
 */
class CompletedToolCalls {
  private readonly pending = new Map<string, { call: FunctionCallItem; responseId: string }>()
  private readonly settled = new Set<string>()
  private readonly finished = new Map<string, string>()
  private readonly run: (call: FunctionCallItem) => void

  constructor(run: (call: FunctionCallItem) => void) {
    this.run = run
  }

  argumentsDone(call: FunctionCallItem, responseId: string): void {
    const callId = String(call.call_id ?? '')

    if (!callId || this.settled.has(callId)) {
      return
    }

    const status = responseId ? this.finished.get(responseId) : undefined

    if (status) {
      this.settle(call, status)
    } else {
      this.pending.set(callId, { call, responseId })
    }
  }

  itemDone(item: FunctionCallItem | undefined): void {
    if (item?.type === 'function_call' && item.call_id && !this.settled.has(item.call_id)) {
      const stashed = this.pending.get(item.call_id)?.call
      this.settle({ ...stashed, ...item }, item.status ?? '')
    }
  }

  responseDone(responseId: string, status: string, output: FunctionCallItem[] = []): void {
    if (responseId) {
      this.finished.set(responseId, status)

      if (this.finished.size > 64) {
        this.finished.delete(this.finished.keys().next().value as string)
      }
    }

    for (const item of output) {
      if (item.type === 'function_call' && item.call_id && !this.settled.has(item.call_id)) {
        this.settle({ ...this.pending.get(item.call_id)?.call, ...item }, item.status ?? status)
      }
    }

    for (const [callId, entry] of [...this.pending]) {
      if (!entry.responseId || entry.responseId === responseId) {
        this.settle(entry.call, status)
        this.pending.delete(callId)
      }
    }
  }

  private settle(call: FunctionCallItem, status: string): void {
    const callId = String(call.call_id ?? '')
    this.settled.add(callId)
    this.pending.delete(callId)

    if (status === 'completed') {
      this.run(call)
    }
  }
}

function errorText(event: GrokServerEvent): string {
  const detail = event.error ?? event.message ?? 'Grok Voice error'

  if (typeof detail === 'string') {
    return detail
  }

  const message = (detail as { message?: unknown }).message

  return typeof message === 'string' ? message : JSON.stringify(detail)
}

export class GrokLiveSession implements VoiceLiveTransport {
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
  private micStream: null | MediaStream = null
  private micContext: null | AudioContext = null
  private micNode: null | ScriptProcessorNode = null
  private playContext: null | AudioContext = null
  private playHead = 0
  private readonly playing = new Set<AudioBufferSourceNode>()
  /** Assistant transcript of the response in progress (did the model speak before handing off?). */
  private responseTranscript = ''
  private abortHandshake: (() => void) | null = null
  /**
   * The one response the server may run at a time (xAI refuses a second): `requested` from the moment
   * we send a forced message or `response.create` until the server acknowledges it
   * (`response.created`), then `active` until that response's own `response.done`.
   */
  private slot: 'active' | 'free' | 'requested' = 'free'
  private activeResponseId = ''
  private ackTimer: number | undefined = undefined
  private readonly speechQueue: string[] = []
  /** Sent once the response in progress is done and the user is not talking. */
  private readonly afterResponse: Array<() => void> = []
  private userSpeaking = false
  /**
   * The user's turn after they stop talking: `awaiting` the server's answer (up to
   * USER_TURN_SETTLE_MS), then `answering` until that answer's response.done. No turn of ours
   * starts until it is `idle` again, so a late response.done of the reply they cut off cannot
   * release deferred work ahead of their answer.
   */
  private userTurn: 'answering' | 'awaiting' | 'idle' = 'idle'
  private answerResponseId = ''
  private settleTimer: number | undefined = undefined
  /** Assistant audio items still scheduled, in play order (several when replies queue back to back). */
  private scheduled: ScheduledItem[] = []
  private readonly toolCalls = new CompletedToolCalls(call => this.onToolCall(call))
  sessionId: null | string = null
  activeDelegationId: null | string = null

  constructor(handlers: VoiceLiveHandlers, owner: null | OwnerScope = null) {
    this.handlers = handlers
    this.owner = owner
  }

  get connected(): boolean {
    return this.configured && this.socket?.readyState === WS_OPEN
  }

  contextWindow(): LiveTranscriptFragment[] {
    return transcriptWindow(this.transcript)
  }

  async start(history: LiveHistoryMessage[]): Promise<void> {
    if (this.socket || this.startedAt) {
      throw new Error('Grok Voice session already started')
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new DOMException('Microphone capture is unavailable here', 'NotSupportedError')
    }

    this.startedAt = Date.now()
    // Mint (or take the prewarmed grant) while the mic opens.
    const grant = takeLiveGrant<GrokGrant>('grok-live', this.owner, history)
    grant.catch(() => undefined)

    try {
      await this.openMic()
      const minted = await grant

      // Ended while the mic or the mint was pending: dial nothing.
      if (this.finalized) {
        this.teardown()

        return
      }

      if (!minted.token || !minted.url || !minted.session_update) {
        throw new Error('Grok Voice session creation failed')
      }

      this.greeting = typeof minted.greeting === 'string' ? minted.greeting.trim() : ''
      this.sessionId = `grok_${this.startedAt}`
      const fallback = parseAuthFallback(minted.auth_fallback)

      if (fallback) {
        this.handlers.onAuthFallback?.(fallback)
      }

      await this.openSocket(minted.url, minted.token, minted.session_update)
    } catch (error) {
      this.teardown()

      // A hangup mid-handshake already reported the close; its handshake error is noise.
      if (this.finalized) {
        return
      }

      throw error
    }
  }

  private openSocket(url: string, token: string, sessionUpdate: Record<string, unknown>): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      const socket = new WebSocket(url, [`xai-client-secret.${token}`])
      this.socket = socket
      let opened = false

      const timer = globalThis.setTimeout(() => {
        if (!opened) {
          reject(new Error('Grok Voice did not answer the call in time.'))
        }
      }, CONNECT_TIMEOUT_MS)

      // teardown() detaches onclose, so a hangup mid-handshake settles the open here.
      this.abortHandshake = () => {
        globalThis.clearTimeout(timer)
        reject(new Error('Grok Voice call closed while connecting.'))
      }

      // Attached before open: the server can send events during the handshake.
      socket.onmessage = event => this.handleRaw(event.data)
      socket.onopen = () => {
        opened = true
        this.abortHandshake = null
        globalThis.clearTimeout(timer)
        this.send(sessionUpdate)

        for (const frame of this.pendingFrames) {
          this.send({ audio: frame, type: 'input_audio_buffer.append' })
        }

        this.pendingFrames = []
        resolve()
      }
      socket.onerror = () => {
        if (!opened) {
          globalThis.clearTimeout(timer)
          reject(new Error('Could not connect to Grok Voice.'))
        }
      }
      socket.onclose = event => {
        globalThis.clearTimeout(timer)

        if (!opened) {
          reject(new Error(event.reason || 'Grok Voice closed the call during setup.'))

          return
        }

        this.finish('connection_lost')
      }
    })
  }

  private send(payload: Record<string, unknown>): boolean {
    if (!this.socket || this.socket.readyState !== WS_OPEN) {
      return false
    }

    this.socket.send(JSON.stringify(payload))

    return true
  }

  // ── Server events ─────────────────────────────────────────────────────────

  private readonly eventHandlers: Readonly<Record<string, (event: GrokServerEvent) => void>> = {
    'conversation.item.input_audio_transcription.completed': event => this.onUserTranscript(event),
    error: event => this.handlers.onError(errorText(event), false),
    'input_audio_buffer.speech_started': () => this.onUserSpeechStarted(),
    'input_audio_buffer.speech_stopped': () => this.onUserSpeechStopped(),
    'response.audio.delta': event => this.onAudio(event),
    'response.audio_transcript.delta': event => this.onAssistantTranscript(event.delta),
    'response.created': event => this.onResponseCreated(event),
    'response.done': event => this.onResponseDone(event),
    'response.function_call_arguments.done': event =>
      this.toolCalls.argumentsDone(event, String(event.response_id ?? '')),
    'response.output_item.done': event => this.toolCalls.itemDone(event.item),
    'response.output_audio.delta': event => this.onAudio(event),
    'response.output_audio_transcript.delta': event => this.onAssistantTranscript(event.delta),
    'session.updated': () => this.onConfigured()
  }

  private handleRaw(data: unknown): void {
    if (typeof data !== 'string') {
      return
    }

    let event: GrokServerEvent

    try {
      event = JSON.parse(data) as GrokServerEvent
    } catch {
      return
    }

    this.eventHandlers[String(event.type ?? '')]?.(event)
  }

  private onConfigured(): void {
    if (this.configured) {
      return
    }

    this.configured = true

    if (this.greeting) {
      this.speakVerbatim(this.greeting)
    }
  }

  private onUserTranscript(event: GrokServerEvent): void {
    // Interim results repeat the same utterance; only the final one counts.
    if (event.status !== 'in_progress') {
      this.pushTranscript('user', event.transcript)
    }
  }

  private pushTranscript(speaker: 'assistant' | 'user', text: unknown): void {
    if (typeof text !== 'string' || !text) {
      return
    }

    const now = Date.now()
    const fragment: LiveTranscriptFragment = {
      endMs: now,
      speaker,
      startMs: now,
      text: speaker === 'user' ? `${text} ` : text
    }
    this.transcript.push(fragment)

    if (this.transcript.length > 2_000) {
      this.transcript.splice(0, this.transcript.length - 1_500)
    }

    this.handlers.onTranscript?.(fragment)
  }

  private onAssistantTranscript(delta: unknown): void {
    if (typeof delta === 'string') {
      this.responseTranscript += delta
    }

    this.pushTranscript('assistant', delta)
  }

  private onResponseCreated(event: GrokServerEvent): void {
    window.clearTimeout(this.ackTimer)
    this.slot = 'active'
    this.activeResponseId = String(event.response?.id ?? '')
    this.responseTranscript = ''

    if (this.userTurn === 'awaiting') {
      window.clearTimeout(this.settleTimer)
      this.userTurn = 'answering'
      this.answerResponseId = this.activeResponseId
    }
  }

  private onResponseDone(event: GrokServerEvent): void {
    const responseId = String(event.response?.id ?? '')
    // Tool calls first: a hand-off's follow-up turn then queues behind this response's release.
    this.toolCalls.responseDone(responseId, String(event.response?.status ?? ''), event.response?.output)

    if (this.userTurn === 'answering' && (!this.answerResponseId || responseId === this.answerResponseId)) {
      this.userTurn = 'idle'
    }

    // Only the response holding the slot frees it: an older response ending late, or one ending while
    // ours is still unacknowledged, must not let a second response start.
    if (this.slot !== 'active' || (responseId && this.activeResponseId && responseId !== this.activeResponseId)) {
      // The user's answer may have just ended while another response holds the slot: pump re-checks.
      this.pump()

      return
    }

    this.releaseSlot()
  }

  private reserveSlot(): void {
    this.slot = 'requested'
    this.activeResponseId = ''
    // The never-acknowledged check reads this response's words, not the last reply's.
    this.responseTranscript = ''
    window.clearTimeout(this.ackTimer)
    this.ackTimer = window.setTimeout(() => {
      if (this.slot === 'requested') {
        this.releaseSlot()
      }
    }, RESPONSE_ACK_MS)
  }

  private releaseSlot(): void {
    window.clearTimeout(this.ackTimer)
    this.slot = 'free'
    this.activeResponseId = ''
    this.pump()
  }

  /** Whether a turn of ours may start now: the slot is free and the user neither talks nor awaits an answer. */
  private canStartTurn(): boolean {
    return this.slot === 'free' && !this.userSpeaking && this.userTurn === 'idle'
  }

  /** Start what waited: queued speech first, then deferred turns (progress lines, a hand-off's restatement). */
  private pump(): void {
    if (!this.canStartTurn()) {
      return
    }

    const queued = this.speechQueue.shift()

    if (queued) {
      this.sendForcedMessage(queued)

      return
    }

    for (const next of this.afterResponse.splice(0)) {
      next()
    }
  }

  /** Ask the model for a turn now, or once the slot is free and the user is not talking. */
  private requestResponse(): void {
    const create = () => {
      this.reserveSlot()
      this.send({ type: 'response.create' })
    }

    if (!this.canStartTurn()) {
      this.afterResponse.splice(0, this.afterResponse.length, create)
    } else {
      create()
    }
  }

  private onUserSpeechStarted(): void {
    this.userSpeaking = true
    this.userTurn = 'idle'
    window.clearTimeout(this.settleTimer)
    this.truncatePlaying()
    this.flushPlayback()
    this.handlers.onUserSpeaking?.(true)
  }

  private onUserSpeechStopped(): void {
    this.userSpeaking = false
    this.handlers.onUserSpeaking?.(false)
    // The server's answer to what the user just said comes first; only when none starts in time does
    // our own work run.
    this.userTurn = 'awaiting'
    this.answerResponseId = ''
    window.clearTimeout(this.settleTimer)
    this.settleTimer = window.setTimeout(() => {
      if (this.userTurn === 'awaiting') {
        this.userTurn = 'idle'
        this.pump()
      }
    }, USER_TURN_SETTLE_MS)
  }

  /** Cut each interrupted item's stored audio at what was actually heard (zero for a queued item not
   *  yet started), so the model's context holds only what the user heard (`conversation.item.truncate`). */
  private truncatePlaying(): void {
    const items = this.scheduled
    const context = this.playContext
    this.scheduled = []

    if (!context || this.playing.size === 0) {
      return
    }

    const now = context.currentTime

    for (const item of items) {
      if (now < itemEnd(item)) {
        this.send({
          audio_end_ms: heardMs(item, now),
          content_index: item.contentIndex,
          item_id: item.id,
          type: 'conversation.item.truncate'
        })
      }
    }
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

    // The model often calls the tool without a word: give it a turn to restate the task
    // ("I'll grab the top three from Hacker News."). A steer or a cancel always gets one, to confirm.
    const spoke = this.responseTranscript.split(/\s+/).filter(Boolean).length >= SPOKEN_ACK_MIN_WORDS

    if (tool.action !== 'ask' || !spoke) {
      this.requestResponse()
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

  /** Exact text in the voice, no model pass (xAI `force_message`). */
  /** A forced message cuts off the one still being spoken, so each waits for the last to finish. */
  private speakVerbatim(text: string): void {
    const trimmed = text.trim()

    if (!trimmed) {
      return
    }

    if (!this.canStartTurn() || this.speechQueue.length > 0) {
      this.speechQueue.push(trimmed)

      return
    }

    this.sendForcedMessage(trimmed)
  }

  private sendForcedMessage(text: string): void {
    // The server runs a forced message as a full response (created → done); it holds the slot from now.
    this.reserveSlot()
    this.send({
      item: {
        content: [{ text, type: 'output_text' }],
        interruptible: true,
        role: 'assistant',
        type: 'force_message'
      },
      type: 'conversation.item.create'
    })
  }

  private systemNote(text: string): void {
    this.send({
      item: { content: [{ text, type: 'input_text' }], role: 'system', type: 'message' },
      type: 'conversation.item.create'
    })
  }

  // ── Audio ─────────────────────────────────────────────────────────────────

  private async openMic(): Promise<void> {
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: { autoGainControl: true, echoCancellation: true, noiseSuppression: true }
    })

    if (typeof AudioContext === 'undefined') {
      return
    }

    const context = new AudioContext({ sampleRate: INPUT_SAMPLE_RATE })
    this.micContext = context
    const source = context.createMediaStreamSource(this.micStream)
    const node = context.createScriptProcessor(4096, 1, 1)
    this.micNode = node
    let carry = new Float32Array(0)

    node.onaudioprocess = event => {
      const input = resampleLinear(event.inputBuffer.getChannelData(0), context.sampleRate, INPUT_SAMPLE_RATE)
      const merged = new Float32Array(carry.length + input.length)
      merged.set(carry)
      merged.set(input, carry.length)
      let offset = 0

      while (merged.length - offset >= MIC_FRAME_SAMPLES) {
        this.emitFrame(merged.subarray(offset, offset + MIC_FRAME_SAMPLES))
        offset += MIC_FRAME_SAMPLES
      }

      carry = merged.slice(offset)
    }

    // A silent sink keeps the processor running without monitoring the mic.
    const sink = context.createGain()
    sink.gain.value = 0
    source.connect(node)
    node.connect(sink)
    sink.connect(context.destination)
  }

  private emitFrame(frame: Float32Array): void {
    if (this.muted) {
      return
    }

    const pcm = float32ToPcm16(frame)
    const b64 = base64FromBytes(new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength))

    if (this.socket?.readyState === WS_OPEN) {
      this.send({ audio: b64, type: 'input_audio_buffer.append' })
    } else if (this.pendingFrames.length < PENDING_FRAME_LIMIT) {
      this.pendingFrames.push(b64)
    }
  }

  private onAudio(event: GrokServerEvent): void {
    const b64 = event.delta ?? event.audio

    if (!b64 || typeof AudioContext === 'undefined') {
      return
    }

    this.playContext ??= new AudioContext({ sampleRate: OUTPUT_SAMPLE_RATE })
    const context = this.playContext
    const bytes = bytesFromBase64(b64)
    const pcm = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2))
    const floats = new Float32Array(pcm.length)

    for (let i = 0; i < pcm.length; i += 1) {
      floats[i] = pcm[i] / 32_768
    }

    const samples = resampleLinear(floats, OUTPUT_SAMPLE_RATE, context.sampleRate)
    const buffer = context.createBuffer(1, samples.length, context.sampleRate)
    buffer.getChannelData(0).set(samples)
    const source = context.createBufferSource()
    source.buffer = buffer
    source.connect(context.destination)
    const startAt = Math.max(context.currentTime + 0.02, this.playHead)
    this.playHead = startAt + buffer.duration
    this.schedule(event, startAt, buffer.duration, context.currentTime)
    this.playing.add(source)

    if (this.playing.size === 1) {
      this.handlers.onSpeakingChange?.(true)
    }

    source.onended = () => {
      this.playing.delete(source)

      if (this.playing.size === 0) {
        this.handlers.onSpeakingChange?.(false)
      }
    }

    source.start(startAt)
  }

  private schedule(event: GrokServerEvent, at: number, duration: number, now: number): void {
    const itemId = String(event.item_id ?? '')

    if (!itemId) {
      return
    }

    // Items already heard in full need no truncation, except the one this chunk continues after an
    // underrun: its heard prefix still counts toward where a barge-in cuts it.
    const tail = this.scheduled.at(-1)
    this.scheduled = this.scheduled.filter(item => itemEnd(item) > now || (item === tail && item.id === itemId))
    const last = this.scheduled.at(-1)

    if (last?.id === itemId) {
      last.chunks.push({ at, duration })
    } else {
      this.scheduled.push({ chunks: [{ at, duration }], contentIndex: Number(event.content_index ?? 0), id: itemId })
    }
  }

  /** The user started talking: the server cut its response, drop what is queued locally. */
  private flushPlayback(): void {
    const wasPlaying = this.playing.size > 0
    this.speechQueue.length = 0

    for (const source of this.playing) {
      source.onended = null

      try {
        source.stop()
      } catch {
        // already stopped
      }
    }

    this.playing.clear()
    this.playHead = 0
    this.scheduled = []

    if (wasPlaying) {
      this.handlers.onSpeakingChange?.(false)
    }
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
      this.speakVerbatim(chunk)
    }
  }

  progress(_delegationId: null | string, note: null | string): void {
    this.instruct(progressInstruction(note))
  }

  wrapUp(_delegationId: null | string, fullAnswer: string, remainingItems: number): void {
    this.instruct(wrapUpInstruction(fullAnswer, remainingItems))
  }

  instruct(content: string): void {
    const text = content.replace(/\s+/g, ' ').trim()

    if (text) {
      this.systemNote(`[System] ${text}`)
      this.requestResponse()
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted

    for (const track of this.micStream?.getAudioTracks() ?? []) {
      track.enabled = !muted
    }
  }

  close(): void {
    this.finish('close_requested')
  }

  private teardown(): void {
    window.clearTimeout(this.ackTimer)
    window.clearTimeout(this.settleTimer)
    this.flushPlayback()

    if (this.micNode) {
      this.micNode.onaudioprocess = null
      this.micNode.disconnect()
      this.micNode = null
    }

    void this.micContext?.close().catch(() => undefined)
    void this.playContext?.close().catch(() => undefined)
    this.micContext = null
    this.playContext = null
    this.micStream?.getTracks().forEach(track => track.stop())
    this.micStream = null
    this.pendingFrames = []
    const abortHandshake = this.abortHandshake
    this.abortHandshake = null
    abortHandshake?.()
    const socket = this.socket
    this.socket = null

    if (socket) {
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
