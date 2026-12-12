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
 * The OpenAI-Realtime-shaped WebSocket engines as the voice of Hermes: Grok
 * Voice (xAI) and ElevenLabs Realtime, one transport and one row per vendor.
 *
 * The gateway mints a short-lived client secret and builds the
 * `session.update` (persona, the shared ask/steer/cancel hand-off tools, VAD,
 * audio formats) — `speech/voice/grok_live.py` / `elevenlabs_live.py`, via
 * `voice-live-grant.ts` so a prewarmed grant is used when there is one. This
 * module owns the transport: the WebSocket (the token rides the subprotocol:
 * browsers cannot set upgrade headers), PCM16 mic frames, 24 kHz PCM16
 * playback with barge-in flush, transcripts, and tool calls turned into
 * Hermes delegations.
 *
 * Hermes' streamed reply is spoken sentence by sentence, one at a time: xAI
 * takes the exact text as a `force_message` (no second model pass); ElevenLabs
 * has no such item, so each sentence is a marked line the model is asked to
 * say word for word. Grok salvaged from #163685 (Jaaneek) and #111940
 * (pswong661-eng).
 */

export type RealtimeSocketEngine = 'elevenlabs-live' | 'grok-live'

interface RealtimeSocketVendor {
  label: string
  inputSampleRate: number
  /** WebSocket subprotocols carrying the minted secret. */
  protocols: (token: string) => string[]
  /** The client events that make the voice say `text` (the reply's next sentence). */
  sayEvents: (text: string) => Array<Record<string, unknown>>
}

function systemItem(text: string): Record<string, unknown> {
  return {
    item: { content: [{ text, type: 'input_text' }], role: 'system', type: 'message' },
    type: 'conversation.item.create'
  }
}

export const REALTIME_SOCKET_VENDORS: Readonly<Record<RealtimeSocketEngine, RealtimeSocketVendor>> = {
  // https://elevenlabs.io/docs/eleven-agents/guides/openai-realtime-compatibility — the OpenAI
  // Realtime SDK's browser auth: the secret in an `openai-insecure-api-key.` subprotocol.
  'elevenlabs-live': {
    inputSampleRate: 24_000,
    label: 'ElevenLabs',
    protocols: token => ['realtime', `openai-insecure-api-key.${token}`],
    sayEvents: text => [systemItem(`[Say to the user] ${text}`), { type: 'response.create' }]
  },
  'grok-live': {
    inputSampleRate: 16_000,
    label: 'Grok Voice',
    protocols: token => [`xai-client-secret.${token}`],
    sayEvents: text => [
      {
        item: { content: [{ text, type: 'output_text' }], interruptible: true, role: 'assistant', type: 'force_message' },
        type: 'conversation.item.create'
      }
    ]
  }
}

interface RealtimeGrant extends Record<string, unknown> {
  auth_fallback?: unknown
  greeting?: string
  session_update?: Record<string, unknown>
  token?: string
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
}

const OUTPUT_SAMPLE_RATE = 24_000
/** ~100 ms per append (xAI guidance). */
const MIC_FRAME_MS = 100
const PENDING_FRAME_LIMIT = 50
const CONNECT_TIMEOUT_MS = 15_000
const WS_OPEN = 1
/** A tool-call response whose transcript has fewer words than this did not acknowledge the hand-off. */
const SPOKEN_ACK_MIN_WORDS = 2
// A spoken sentence that never starts (dropped server-side) must not hold the queue.
const SPOKEN_LINE_START_MS = 2_500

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

function errorText(event: RealtimeServerEvent, label: string): string {
  const detail = event.error ?? event.message ?? `${label} error`

  if (typeof detail === 'string') {
    return detail
  }

  const message = (detail as { message?: unknown }).message

  return typeof message === 'string' ? message : JSON.stringify(detail)
}

export class RealtimeSocketLiveSession implements VoiceLiveTransport {
  private readonly engine: RealtimeSocketEngine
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
  private micStream: null | MediaStream = null
  private micContext: null | AudioContext = null
  private micNode: null | ScriptProcessorNode = null
  private playContext: null | AudioContext = null
  private playHead = 0
  private readonly playing = new Set<AudioBufferSourceNode>()
  /** Assistant transcript of the response in progress (did the model speak before handing off?). */
  private responseTranscript = ''
  private abortHandshake: (() => void) | null = null
  private responseActive = false
  private readonly speechQueue: string[] = []
  private spokenStartTimer: number | undefined = undefined
  /** Sent once the response in progress is done: xAI refuses a second response while one runs. */
  private readonly afterResponse: Array<() => void> = []
  sessionId: null | string = null
  activeDelegationId: null | string = null

  constructor(engine: RealtimeSocketEngine, handlers: VoiceLiveHandlers, owner: null | OwnerScope = null) {
    this.engine = engine
    this.vendor = REALTIME_SOCKET_VENDORS[engine]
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
      await this.openMic()
      const minted = await grant

      // Ended while the mic or the mint was pending: dial nothing.
      if (this.finalized) {
        this.teardown()

        return
      }

      if (!minted.token || !minted.url || !minted.session_update) {
        throw new Error(`${this.vendor.label} session creation failed`)
      }

      this.greeting = typeof minted.greeting === 'string' ? minted.greeting.trim() : ''
      this.sessionId = `${this.engine}_${this.startedAt}`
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
      const socket = new WebSocket(url, this.vendor.protocols(token))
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
          reject(new Error(`Could not connect to ${this.vendor.label}.`))
        }
      }
      socket.onclose = event => {
        globalThis.clearTimeout(timer)

        if (!opened) {
          reject(new Error(event.reason || `${this.vendor.label} closed the call during setup.`))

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

  private readonly eventHandlers: Readonly<Record<string, (event: RealtimeServerEvent) => void>> = {
    'conversation.item.input_audio_transcription.completed': event => this.onUserTranscript(event),
    error: event => this.handlers.onError(errorText(event, this.vendor.label), false),
    'input_audio_buffer.speech_started': () => {
      this.flushPlayback()
      this.handlers.onUserSpeaking?.(true)
    },
    'input_audio_buffer.speech_stopped': () => this.handlers.onUserSpeaking?.(false),
    'response.audio.delta': event => this.onAudio(event),
    'response.audio_transcript.delta': event => this.onAssistantTranscript(event.delta),
    'response.created': () => {
      this.responseActive = true
      this.responseTranscript = ''
    },
    'response.done': () => this.onResponseDone(),
    'response.function_call_arguments.done': event => this.onToolCall(event),
    'response.output_audio.delta': event => this.onAudio(event),
    'response.output_audio_transcript.delta': event => this.onAssistantTranscript(event.delta),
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

  private onUserTranscript(event: RealtimeServerEvent): void {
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

  private onResponseDone(): void {
    this.responseActive = false
    window.clearTimeout(this.spokenStartTimer)
    const queued = this.speechQueue.shift()

    if (queued) {
      this.sendSpokenLine(queued)

      return
    }

    for (const next of this.afterResponse.splice(0)) {
      next()
    }
  }

  /** Ask the model for a turn now, or once the response in progress is done. */
  private requestResponse(): void {
    const create = () => this.send({ type: 'response.create' })

    if (this.responseActive) {
      this.afterResponse.splice(0, this.afterResponse.length, create)
    } else {
      create()
    }
  }

  private onToolCall(event: RealtimeServerEvent): void {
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

  /** The reply's next sentence in the voice. A new one cuts off the one still being spoken (xAI
   *  `force_message`; a second response is refused while one runs), so each waits for the last. */
  private speakVerbatim(text: string): void {
    const trimmed = text.trim()

    if (!trimmed) {
      return
    }

    if (this.responseActive || this.speechQueue.length > 0) {
      this.speechQueue.push(trimmed)

      return
    }

    this.sendSpokenLine(trimmed)
  }

  private sendSpokenLine(text: string): void {
    // response.created marks it active; until then nothing else may start speaking over it.
    // The never-started check reads this message's words, not the last reply's.
    this.responseActive = true
    this.responseTranscript = ''
    window.clearTimeout(this.spokenStartTimer)
    this.spokenStartTimer = window.setTimeout(() => {
      if (!this.responseTranscript) {
        this.onResponseDone()
      }
    }, SPOKEN_LINE_START_MS)

    for (const event of this.vendor.sayEvents(text)) {
      this.send(event)
    }
  }

  private systemNote(text: string): void {
    this.send(systemItem(text))
  }

  // ── Audio ─────────────────────────────────────────────────────────────────

  private async openMic(): Promise<void> {
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: { autoGainControl: true, echoCancellation: true, noiseSuppression: true }
    })

    if (typeof AudioContext === 'undefined') {
      return
    }

    const inputRate = this.vendor.inputSampleRate
    const frameSamples = (inputRate * MIC_FRAME_MS) / 1_000
    const context = new AudioContext({ sampleRate: inputRate })
    this.micContext = context
    const source = context.createMediaStreamSource(this.micStream)
    const node = context.createScriptProcessor(4096, 1, 1)
    this.micNode = node
    let carry = new Float32Array(0)

    node.onaudioprocess = event => {
      const input = resampleLinear(event.inputBuffer.getChannelData(0), context.sampleRate, inputRate)
      const merged = new Float32Array(carry.length + input.length)
      merged.set(carry)
      merged.set(input, carry.length)
      let offset = 0

      while (merged.length - offset >= frameSamples) {
        this.emitFrame(merged.subarray(offset, offset + frameSamples))
        offset += frameSamples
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

  private onAudio(event: RealtimeServerEvent): void {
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
