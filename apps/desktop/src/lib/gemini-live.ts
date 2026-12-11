import { type OwnerScope, ownerScoped } from '@/api/client'
import { hermesApi } from '@/hermes'

import {
  chunkForCommentary,
  type LiveHistoryMessage,
  type LiveTranscriptFragment,
  type VoiceLiveHandlers,
  type VoiceLiveTransport
} from './voice-live'

/**
 * Gemini Live voice chat: full-duplex native-audio voice frontend over the
 * Gemini Live WebSocket API that DELEGATES real work to Hermes.
 *
 * The Hermes gateway mints a short-lived single-use ephemeral token via
 * `POST /api/audio/voice-live/gemini/session` (the user's Gemini API key never
 * reaches the renderer). This module owns the transport only: 16 kHz PCM16
 * microphone capture (AudioWorklet with ScriptProcessorNode fallback + linear
 * resampling), 24 kHz PCM16 playback with immediate barge-in flush, tool-call
 * delegation (`ask_hermes`, `steer_hermes`, `cancel_hermes`), quiet-moment
 * update scheduling, deferred `goAway` rotation, session resumption, and
 * pre-first-audio quota fallback.
 */

const INPUT_SAMPLE_RATE = 16_000
const OUTPUT_SAMPLE_RATE = 24_000
const MIC_CHUNK_SAMPLES = 1_024
const SETUP_TIMEOUT_MS = 15_000
const RECONNECT_ATTEMPTS = 4
const GO_AWAY_FALLBACK_MS = 4_000
const USER_SPEAKING_IDLE_MS = 2_500
const NOTICE_USER_WAIT_MAX_MS = 8_000
const APPEND_CHAR_LIMIT = 1_400
const CONTEXT_WINDOW_MS = 5 * 60_000
const CONTEXT_MAX_FRAGMENTS = 80
const FALLBACK_MODEL = 'gemini-2.5-flash-native-audio-latest'
const MIC_WORKLET_NAME = 'hermes-gemini-mic-capture'

const MIC_WORKLET_SOURCE = `
class HermesGeminiMicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buffer = new Float32Array(${MIC_CHUNK_SAMPLES});
    this._offset = 0;
  }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    let index = 0;
    while (index < channel.length) {
      const take = Math.min(channel.length - index, this._buffer.length - this._offset);
      this._buffer.set(channel.subarray(index, index + take), this._offset);
      this._offset += take;
      index += take;
      if (this._offset >= this._buffer.length) {
        const chunk = this._buffer;
        this._buffer = new Float32Array(${MIC_CHUNK_SAMPLES});
        this._offset = 0;
        this.port.postMessage(chunk, [chunk.buffer]);
      }
    }
    return true;
  }
}
registerProcessor('${MIC_WORKLET_NAME}', HermesGeminiMicCapture);
`

type GeminiPhase = 'idle' | 'connecting' | 'live' | 'reconnecting' | 'closed'

interface GeminiSessionResponse {
  ok: boolean
  token?: string
  ws_url?: string
  model?: string
  voice?: string
  expires_at?: string
  resumed?: boolean
  error?: string
  detail?: string
}

interface GeminiFunctionCall {
  id?: string
  name: string
  args?: Record<string, unknown>
}

interface GeminiServerFrame {
  setupComplete?: Record<string, unknown>
  sessionResumptionUpdate?: {
    resumable?: boolean
    newHandle?: string
  }
  goAway?: {
    timeLeft?: string
  }
  toolCall?: {
    functionCalls?: GeminiFunctionCall[]
  }
  toolCallCancellation?: {
    ids?: string[]
  }
  serverContent?: {
    interrupted?: boolean
    turnComplete?: boolean
    inputTranscription?: { text?: string }
    outputTranscription?: { text?: string }
    modelTurn?: {
      parts?: Array<{
        inlineData?: { data?: string; mimeType?: string }
      }>
    }
  }
}

type GeminiServerContent = NonNullable<GeminiServerFrame['serverContent']>

interface PendingNotice {
  text: string
  ignoreUserBusy: boolean
}

interface CloseClassification {
  final: boolean
  quota: boolean
  message: string
}

function classifyClose(code?: number, rawReason?: string): CloseClassification {
  const reason = (rawReason ?? '').trim()
  const quota = /quota|rate limit|resource.?exhausted|billing/i.test(reason)
  let message = reason ? `Gemini closed the call: ${reason}` : 'Gemini closed the call.'

  if (quota) {
    message =
      'This Gemini key is out of quota for this model. Pick another Live model or check billing at aistudio.google.com.'
  } else if (code === 1008 && /api key|permission|auth|token/i.test(reason)) {
    message = `Gemini rejected the key or token: ${reason}`
  }

  return {
    final: quota || code === 1008 || code === 1007,
    message,
    quota
  }
}

function base64FromBytes(bytes: Uint8Array): string {
  let binary = ''
  const step = 0x8000

  for (let i = 0; i < bytes.length; i += step) {
    const slice = bytes.subarray(i, i + step)
    binary += String.fromCharCode(...slice)
  }

  return btoa(binary)
}

function bytesFromBase64(b64: string): Uint8Array {
  const binary = atob(b64)
  const out = new Uint8Array(binary.length)

  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i)
  }

  return out
}

export function resampleLinear(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate || fromRate <= 0 || toRate <= 0 || input.length === 0) {
    return input
  }

  const ratio = fromRate / toRate
  const length = Math.floor(input.length / ratio)
  const out = new Float32Array(length)

  for (let i = 0; i < length; i += 1) {
    const pos = i * ratio
    const idx = Math.floor(pos)
    const frac = pos - idx
    const a = input[idx] ?? 0
    const b = idx + 1 < input.length ? input[idx + 1] : a
    out[i] = a + (b - a) * frac
  }

  return out
}

export function float32ToPcm16(input: Float32Array): Int16Array {
  const out = new Int16Array(input.length)

  for (let i = 0; i < input.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, input[i]))
    out[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
  }

  return out
}

function rmsLevel(samples: Float32Array): number {
  let sum = 0

  for (let i = 0; i < samples.length; i += 1) {
    sum += samples[i] * samples[i]
  }

  return Math.sqrt(sum / Math.max(1, samples.length))
}

function audioContextCtor(): typeof AudioContext | undefined {
  const g = globalThis as typeof globalThis & { webkitAudioContext?: typeof AudioContext }

  return g.AudioContext ?? g.webkitAudioContext
}

export class GeminiLiveSession implements VoiceLiveTransport {
  private readonly handlers: VoiceLiveHandlers
  private readonly owner: null | OwnerScope
  private phase: GeminiPhase = 'idle'
  private ws: null | WebSocket = null
  private wsGen = 0
  private finalized = false
  private closing = false
  private muted = false
  private startedAt = 0
  private seedHistory: LiveHistoryMessage[] = []
  private model = ''
  private voice = ''
  private resumeHandle = ''
  private noSearch = false
  private quotaStep = 0
  private receivedModelAudio = false
  private reconnecting = false
  private delegationCounter = 0

  // Audio capture
  private micStream: null | MediaStream = null
  private micCtx: null | AudioContext = null
  private micSource: null | MediaStreamAudioSourceNode = null
  private micWorkletNode: null | AudioWorkletNode = null
  private micScriptNode: null | ScriptProcessorNode = null
  private micSink: null | GainNode = null

  // Audio playback
  private outCtx: null | AudioContext = null
  private outGain: null | GainNode = null
  private playHead = 0
  private readonly playing = new Set<AudioBufferSourceNode>()
  private modelSpeaking = false
  private lastModelAudioAt = 0

  // Turn / speaking tracking
  private turnOpen = false
  private userSpeaking = false
  private userSpeakingTimer: null | ReturnType<typeof setTimeout> = null
  private lastUserVoiceAt = 0
  private noiseFloor = 0.01

  // Deferred goAway rotation
  private goAwayPending = false
  private goAwayTimer: null | ReturnType<typeof setTimeout> = null

  // Quiet-moment update queue
  private readonly pendingNotices: PendingNotice[] = []
  private noticesSince = 0
  private noticeTimer: null | ReturnType<typeof setTimeout> = null

  // Transcript & tool cancellations
  private transcript: LiveTranscriptFragment[] = []
  private readonly cancelledCalls = new Set<string>()

  sessionId: null | string = null
  activeDelegationId: null | string = null

  constructor(handlers: VoiceLiveHandlers, owner: null | OwnerScope = null) {
    this.handlers = handlers
    this.owner = owner
  }

  get connected(): boolean {
    return this.phase === 'live' && this.ws?.readyState === WebSocket.OPEN
  }

  /** Recent conversation, oldest first, bounded by time and count. */
  contextWindow(): LiveTranscriptFragment[] {
    const last = this.transcript.at(-1)

    if (!last) {
      return []
    }

    const floor = last.endMs - CONTEXT_WINDOW_MS

    return this.transcript.filter(fragment => fragment.endMs >= floor).slice(-CONTEXT_MAX_FRAGMENTS)
  }

  async start(history: LiveHistoryMessage[]): Promise<void> {
    if (this.phase !== 'idle') {
      throw new Error('Gemini Live session already started')
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new DOMException('Microphone capture is unavailable here', 'NotSupportedError')
    }

    this.seedHistory = history
    this.startedAt = Date.now()
    this.phase = 'connecting'

    try {
      await this.startMic()
      await this.connectWithInitialQuotaFallback()
      this.phase = 'live'
    } catch (error) {
      this.cleanupMediaAndTimers()
      this.closeSocketQuietly(this.ws)
      this.ws = null

      if (!this.finalized) {
        this.phase = 'idle'
      }

      throw error
    }
  }

  private async connectWithInitialQuotaFallback(): Promise<void> {
    while (true) {
      try {
        await this.connectSession({
          history: this.seedHistory,
          model: this.quotaStep >= 2 && this.model !== FALLBACK_MODEL ? FALLBACK_MODEL : undefined
        })

        return
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error)
        const isQuota = /quota|rate limit|resource.?exhausted|billing/i.test(message)

        if (!isQuota || !this.advanceQuotaFallback()) {
          throw error
        }
      }
    }
  }

  private advanceQuotaFallback(): boolean {
    if (this.receivedModelAudio || this.quotaStep >= 2 || this.finalized || this.closing) {
      return false
    }

    if (this.quotaStep === 0) {
      this.quotaStep = 1
      this.noSearch = true

      return true
    }

    if (this.quotaStep === 1 && this.model !== FALLBACK_MODEL) {
      this.quotaStep = 2
      this.noSearch = true

      return true
    }

    return false
  }

  private async mintSession(options: {
    history?: LiveHistoryMessage[]
    model?: string
    resumeHandle?: string
  }): Promise<Required<Pick<GeminiSessionResponse, 'token' | 'ws_url' | 'model' | 'voice'>> & GeminiSessionResponse> {
    const body: Record<string, unknown> = {}

    if (options.resumeHandle) {
      body.resume_handle = options.resumeHandle
    } else if (options.history && options.history.length > 0) {
      body.history = options.history
    }

    const model = options.model ?? (this.model || undefined)
    if (model) {
      body.model = model
    }

    if (this.voice) {
      body.voice = this.voice
    }

    if (this.noSearch) {
      body.no_search = true
    }

    const response = await hermesApi<GeminiSessionResponse>({
      ...ownerScoped(this.owner ?? undefined),
      body,
      method: 'POST',
      path: '/api/audio/voice-live/gemini/session',
      timeoutMs: 45_000
    })

    if (!response?.ok || !response.token || !response.ws_url || !response.model) {
      throw new Error(response?.detail || response?.error || 'Gemini Live session creation failed')
    }

    return {
      ...response,
      model: response.model,
      token: response.token,
      voice: response.voice ?? '',
      ws_url: response.ws_url
    }
  }

  private async connectSession(options: {
    history?: LiveHistoryMessage[]
    model?: string
    resumeHandle?: string
  }): Promise<void> {
    const minted = await this.mintSession(options)
    this.model = minted.model
    this.voice = minted.voice

    if (!this.sessionId || !minted.resumed) {
      this.sessionId = `gemini_${Date.now()}`
    }

    await this.openSocket(minted)
  }

  private openSocket(minted: { model: string; token: string; ws_url: string }): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      const gen = (this.wsGen += 1)
      const url = `${minted.ws_url}?access_token=${encodeURIComponent(minted.token)}`
      const socket = new WebSocket(url)
      socket.binaryType = 'arraybuffer'
      let ready = false
      let settled = false

      const finishReject = (err: Error) => {
        if (!settled) {
          settled = true
          reject(err)
        }
      }

      const setupTimer = globalThis.setTimeout(() => {
        if (!ready) {
          this.closeSocketQuietly(socket)
          finishReject(new Error('Gemini did not answer the call setup in time.'))
        }
      }, SETUP_TIMEOUT_MS)

      const modelPath = minted.model.startsWith('models/') ? minted.model : `models/${minted.model}`

      socket.onopen = () => {
        try {
          socket.send(JSON.stringify({ setup: { model: modelPath } }))
        } catch (err) {
          globalThis.clearTimeout(setupTimer)
          finishReject(err instanceof Error ? err : new Error('Failed to send Gemini Live setup frame.'))
        }
      }

      socket.onmessage = event => {
        const frame = this.parseFrame(event.data)

        if (!frame) {
          return
        }

        if (!ready && frame.setupComplete) {
          ready = true
          globalThis.clearTimeout(setupTimer)
          const previous = this.ws
          this.ws = socket

          if (previous && previous !== socket) {
            this.closeSocketQuietly(previous, 1000, 'replaced')
          }

          if (!settled) {
            settled = true
            resolve()
          }

          return
        }

        if (gen === this.wsGen || socket === this.ws) {
          this.handleFrame(frame)
        }
      }

      socket.onerror = () => {
        if (!ready) {
          globalThis.clearTimeout(setupTimer)
          finishReject(new Error('Could not connect to Gemini Live.'))
        }
      }

      socket.onclose = event => {
        globalThis.clearTimeout(setupTimer)

        if (!ready) {
          const info = classifyClose(event.code, event.reason)
          finishReject(new Error(event.reason ? info.message : 'Gemini closed the call during setup.'))

          return
        }

        if (socket !== this.ws || this.finalized || this.closing) {
          return
        }

        this.ws = null
        const info = classifyClose(event.code, event.reason)

        if (info.quota && this.advanceQuotaFallback()) {
          void this.runQuotaReconnect()

          return
        }

        if (info.final) {
          this.handlers.onError(info.message, true)
          this.finish(info.message)

          return
        }

        void this.reconnect('dropped')
      }
    })
  }

  private parseFrame(data: unknown): null | GeminiServerFrame {
    try {
      const text =
        typeof data === 'string'
          ? data
          : data instanceof ArrayBuffer
            ? new TextDecoder().decode(new Uint8Array(data))
            : ArrayBuffer.isView(data)
              ? new TextDecoder().decode(data)
              : String(data)

      return JSON.parse(text) as GeminiServerFrame
    } catch {
      return null
    }
  }

  private send(frame: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false
    }

    this.ws.send(JSON.stringify(frame))

    return true
  }

  private closeSocketQuietly(socket: null | WebSocket, code = 1000, reason?: string): void {
    if (!socket) {
      return
    }

    try {
      socket.close(code, reason)
    } catch {
      // already closed
    }
  }

  // ── Audio input ─────────────────────────────────────────────────────────────────────────────

  private async startMic(): Promise<void> {
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        autoGainControl: true,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true
      }
    })

    const Ctx = audioContextCtor()

    if (!Ctx) {
      return
    }

    try {
      this.micCtx = new Ctx({ sampleRate: INPUT_SAMPLE_RATE })
    } catch {
      this.micCtx = new Ctx()
    }

    this.micSource = this.micCtx.createMediaStreamSource(this.micStream)
    this.micSink = this.micCtx.createGain()
    this.micSink.gain.value = 0

    const attachedWorklet = await this.tryAttachWorklet(this.micCtx, this.micSource, this.micSink)

    if (!attachedWorklet) {
      this.attachScriptProcessor(this.micCtx, this.micSource, this.micSink)
    }

    this.micSink.connect(this.micCtx.destination)
  }

  private async tryAttachWorklet(
    ctx: AudioContext,
    source: MediaStreamAudioSourceNode,
    sink: GainNode
  ): Promise<boolean> {
    if (
      !ctx.audioWorklet?.addModule ||
      typeof AudioWorkletNode !== 'function' ||
      typeof Blob !== 'function' ||
      typeof URL?.createObjectURL !== 'function'
    ) {
      return false
    }

    const blob = new Blob([MIC_WORKLET_SOURCE], { type: 'application/javascript' })
    const url = URL.createObjectURL(blob)

    try {
      await ctx.audioWorklet.addModule(url)
      const node = new AudioWorkletNode(ctx, MIC_WORKLET_NAME, {
        channelCount: 1,
        numberOfInputs: 1,
        numberOfOutputs: 1
      })

      node.port.onmessage = event => {
        if (event.data instanceof Float32Array) {
          this.handleMicSamples(event.data, ctx.sampleRate)
        }
      }

      source.connect(node)
      node.connect(sink)
      this.micWorkletNode = node

      return true
    } catch {
      return false
    } finally {
      URL.revokeObjectURL(url)
    }
  }

  private attachScriptProcessor(ctx: AudioContext, source: MediaStreamAudioSourceNode, sink: GainNode): void {
    if (typeof ctx.createScriptProcessor !== 'function') {
      return
    }

    const node = ctx.createScriptProcessor(MIC_CHUNK_SAMPLES, 1, 1)

    node.onaudioprocess = event => {
      const input = event.inputBuffer.getChannelData(0)
      this.handleMicSamples(input, ctx.sampleRate)
    }

    source.connect(node)
    node.connect(sink)
    this.micScriptNode = node
  }

  private handleMicSamples(input: Float32Array, sampleRate: number): void {
    const level = rmsLevel(input)
    this.noiseFloor =
      level < this.noiseFloor ? this.noiseFloor * 0.9 + level * 0.1 : this.noiseFloor * 0.998 + level * 0.002

    if (level > Math.max(0.02, this.noiseFloor * 3)) {
      this.lastUserVoiceAt = Date.now()
    }

    if (this.muted || this.phase !== 'live' || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return
    }

    const resampled = resampleLinear(input, sampleRate, INPUT_SAMPLE_RATE)
    const pcm = float32ToPcm16(resampled)

    this.send({
      realtimeInput: {
        audio: {
          data: base64FromBytes(new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength)),
          mimeType: `audio/pcm;rate=${INPUT_SAMPLE_RATE}`
        }
      }
    })
  }

  private stopMic(): void {
    try {
      if (this.micWorkletNode) {
        this.micWorkletNode.port.onmessage = null
        this.micWorkletNode.disconnect()
      }

      if (this.micScriptNode) {
        this.micScriptNode.onaudioprocess = null
        this.micScriptNode.disconnect()
      }

      this.micSource?.disconnect()
      this.micSink?.disconnect()
    } catch {
      // nodes already torn down
    }

    this.micStream?.getTracks().forEach(track => track.stop())
    void this.micCtx?.close().catch(() => undefined)
    this.micWorkletNode = null
    this.micScriptNode = null
    this.micSource = null
    this.micSink = null
    this.micStream = null
    this.micCtx = null
  }

  // ── Audio output ────────────────────────────────────────────────────────────────────────────

  private ensureOutput(): null | AudioContext {
    if (this.outCtx) {
      return this.outCtx
    }

    const Ctx = audioContextCtor()

    if (!Ctx) {
      return null
    }

    try {
      this.outCtx = new Ctx({ sampleRate: OUTPUT_SAMPLE_RATE })
    } catch {
      this.outCtx = new Ctx()
    }

    this.outGain = this.outCtx.createGain()
    this.outGain.connect(this.outCtx.destination)
    this.playHead = 0

    return this.outCtx
  }

  private playPcm(base64: string): void {
    const ctx = this.ensureOutput()
    this.lastModelAudioAt = Date.now()
    this.receivedModelAudio = true

    if (!ctx || !this.outGain) {
      if (!this.modelSpeaking) {
        this.modelSpeaking = true
        this.handlers.onSpeakingChange?.(true)
      }

      return
    }

    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => undefined)
    }

    const bytes = bytesFromBase64(base64)
    const sampleCount = Math.floor(bytes.byteLength / 2)

    if (sampleCount === 0) {
      return
    }

    const samples = new Int16Array(bytes.buffer, bytes.byteOffset, sampleCount)
    const buffer = ctx.createBuffer(1, samples.length, OUTPUT_SAMPLE_RATE)
    const channel = buffer.getChannelData(0)

    for (let i = 0; i < samples.length; i += 1) {
      channel[i] = samples[i] / 0x8000
    }

    const node = ctx.createBufferSource()
    node.buffer = buffer
    node.connect(this.outGain)
    const startAt = Math.max(ctx.currentTime + 0.04, this.playHead)
    node.start(startAt)
    this.playHead = startAt + buffer.duration
    this.playing.add(node)

    node.onended = () => {
      this.playing.delete(node)

      if (this.playing.size === 0) {
        if (this.modelSpeaking) {
          this.modelSpeaking = false
          this.handlers.onSpeakingChange?.(false)
        }

        if (this.goAwayPending && !this.turnOpen) {
          void this.runDeferredGoAway()
        } else {
          this.scheduleNotices(450)
        }
      }
    }

    if (!this.modelSpeaking) {
      this.modelSpeaking = true
      this.handlers.onSpeakingChange?.(true)
    }
  }

  private flushPlayback(): void {
    for (const node of this.playing) {
      try {
        node.onended = null
        node.stop()
      } catch {
        // already stopped
      }
    }

    this.playing.clear()
    this.playHead = 0

    if (this.modelSpeaking) {
      this.modelSpeaking = false
      this.handlers.onSpeakingChange?.(false)
    }
  }

  // ── Frame handling ──────────────────────────────────────────────────────────────────────────

  private setUserSpeaking(speaking: boolean): void {
    if (this.userSpeakingTimer !== null) {
      globalThis.clearTimeout(this.userSpeakingTimer)
      this.userSpeakingTimer = null
    }

    this.userSpeaking = speaking

    if (speaking) {
      this.userSpeakingTimer = globalThis.setTimeout(() => {
        this.userSpeakingTimer = null
        this.userSpeaking = false

        if (this.pendingNotices.length > 0) {
          this.scheduleNotices(0)
        }
      }, USER_SPEAKING_IDLE_MS)
    }
  }

  private pushTranscript(speaker: 'assistant' | 'user', text: string): void {
    const now = Date.now()
    const fragment: LiveTranscriptFragment = {
      endMs: now,
      speaker,
      startMs: now,
      text
    }

    this.transcript.push(fragment)

    if (this.transcript.length > 2_000) {
      this.transcript.splice(0, this.transcript.length - 1_500)
    }

    this.handlers.onTranscript?.(fragment)
  }

  private nextDelegationId(): string {
    this.delegationCounter += 1

    return `gemini_del_${this.delegationCounter}`
  }

  private handleToolCalls(calls: GeminiFunctionCall[]): void {
    for (const call of calls) {
      const callId = call.id ?? this.nextDelegationId()

      if (call.id && this.cancelledCalls.has(call.id)) {
        this.cancelledCalls.delete(call.id)
        continue
      }

      const args = call.args ?? {}

      if (call.name === 'ask_hermes') {
        const request = typeof args.request === 'string' ? args.request.trim() : undefined
        this.activeDelegationId = callId
        this.send({
          toolResponse: {
            functionResponses: [{ id: callId, name: call.name, response: { status: 'working' } }]
          }
        })
        this.handlers.onDelegation(callId, this.contextWindow(), {
          action: 'ask',
          ...(request ? { request } : {})
        })
        continue
      }

      if (call.name === 'steer_hermes') {
        const message =
          typeof args.message === 'string'
            ? args.message.trim()
            : typeof args.request === 'string'
              ? args.request.trim()
              : undefined
        const delegationId = this.activeDelegationId ?? callId
        this.send({
          toolResponse: {
            functionResponses: [{ id: callId, name: call.name, response: { status: 'steered' } }]
          }
        })
        this.handlers.onDelegation(delegationId, this.contextWindow(), {
          action: 'steer',
          ...(message ? { request: message } : {})
        })
        continue
      }

      if (call.name === 'cancel_hermes') {
        const delegationId = this.activeDelegationId ?? callId
        this.activeDelegationId = null
        this.send({
          toolResponse: {
            functionResponses: [{ id: callId, name: call.name, response: { status: 'cancelled' } }]
          }
        })
        this.handlers.onDelegation(delegationId, this.contextWindow(), { action: 'cancel' })
        continue
      }

      this.send({
        toolResponse: {
          functionResponses: [{ id: callId, name: call.name, response: { error: `Unknown tool: ${call.name}` } }]
        }
      })
    }
  }

  private handleFrame(frame: GeminiServerFrame): void {
    if (frame.sessionResumptionUpdate?.resumable && frame.sessionResumptionUpdate.newHandle) {
      this.resumeHandle = frame.sessionResumptionUpdate.newHandle
    }

    if (frame.goAway) {
      this.deferGoAway()
    }

    if (frame.toolCallCancellation?.ids) {
      for (const id of frame.toolCallCancellation.ids) {
        this.cancelledCalls.add(id)
      }
    }

    if (frame.toolCall?.functionCalls) {
      this.handleToolCalls(frame.toolCall.functionCalls)
    }

    const content = frame.serverContent

    if (!content) {
      return
    }

    this.handleServerContent(content)
  }

  // Server-content fields are not mutually exclusive, so dispatch is an
  // ordered call list: each handler self-guards and handles its own field.
  private handleServerContent(content: GeminiServerContent): void {
    this.handleInterrupted(content)
    this.handleInputTranscription(content)
    this.handleModelTurn(content)
    this.handleOutputTranscription(content)
    this.handleTurnComplete(content)
  }

  private handleInterrupted(content: GeminiServerContent): void {
    if (!content.interrupted) {
      return
    }

    this.flushPlayback()
    this.turnOpen = false

    if (this.goAwayPending) {
      void this.runDeferredGoAway()
    }
  }

  private handleInputTranscription(content: GeminiServerContent): void {
    const text = content.inputTranscription?.text

    if (!text) {
      return
    }

    this.setUserSpeaking(true)
    this.pushTranscript('user', text)
  }

  private handleModelTurn(content: GeminiServerContent): void {
    const parts = content.modelTurn?.parts

    if (!parts) {
      return
    }

    this.turnOpen = true
    this.setUserSpeaking(false)

    for (const part of parts) {
      if (part.inlineData?.data && (part.inlineData.mimeType ?? '').startsWith('audio/pcm')) {
        this.playPcm(part.inlineData.data)
      }
    }
  }

  private handleOutputTranscription(content: GeminiServerContent): void {
    const text = content.outputTranscription?.text

    if (!text) {
      return
    }

    const cleaned = text.replace(/<no speech>(\{[^}]*\})?/gi, '')

    if (cleaned) {
      this.pushTranscript('assistant', cleaned)
    }
  }

  private handleTurnComplete(content: GeminiServerContent): void {
    if (!content.turnComplete) {
      return
    }

    this.turnOpen = false
    this.setUserSpeaking(false)

    if (this.playing.size === 0 && this.modelSpeaking) {
      this.modelSpeaking = false
      this.handlers.onSpeakingChange?.(false)
    }

    if (this.goAwayPending && this.playing.size === 0) {
      void this.runDeferredGoAway()
    } else {
      this.scheduleNotices(this.playing.size > 0 ? 0 : 350)
    }
  }

  // ── Deferred goAway & reconnection ──────────────────────────────────────────────────────────

  private clearGoAway(): void {
    this.goAwayPending = false

    if (this.goAwayTimer !== null) {
      globalThis.clearTimeout(this.goAwayTimer)
      this.goAwayTimer = null
    }
  }

  private deferGoAway(): void {
    if (this.finalized || this.closing || this.reconnecting) {
      return
    }

    this.goAwayPending = true

    if (!this.turnOpen && this.playing.size === 0) {
      void this.runDeferredGoAway()

      return
    }

    if (this.goAwayTimer === null) {
      this.goAwayTimer = globalThis.setTimeout(() => {
        this.goAwayTimer = null
        void this.runDeferredGoAway()
      }, GO_AWAY_FALLBACK_MS)
    }
  }

  private async runDeferredGoAway(): Promise<void> {
    if (!this.goAwayPending || this.finalized || this.closing) {
      return
    }

    this.clearGoAway()
    await this.reconnect('goAway')
  }

  private carryOverHistory(): LiveHistoryMessage[] {
    const turns: LiveHistoryMessage[] = []

    for (const fragment of this.contextWindow()) {
      const role = fragment.speaker
      const last = turns.at(-1)

      if (last && last.role === role) {
        last.content[0].text += fragment.text
      } else {
        turns.push({
          content: [{ text: fragment.text, type: role === 'assistant' ? 'output_text' : 'input_text' }],
          role,
          type: 'message'
        })
      }
    }

    const cleaned = turns
      .map(turn => ({
        ...turn,
        content: [{ ...turn.content[0], text: turn.content[0].text.replace(/\s+/g, ' ').trim().slice(0, 1_200) }]
      }))
      .filter(turn => turn.content[0].text.length > 0)

    return cleaned.length > 0 ? cleaned.slice(-24) : this.seedHistory
  }

  private async runQuotaReconnect(): Promise<void> {
    if (this.reconnecting || this.finalized || this.closing) {
      return
    }

    this.reconnecting = true
    this.phase = 'reconnecting'
    this.turnOpen = false
    this.setUserSpeaking(false)
    this.clearGoAway()
    this.flushPlayback()

    try {
      await this.connectWithInitialQuotaFallback()
      this.phase = 'live'
      this.turnOpen = false

      if (this.pendingNotices.length > 0) {
        this.scheduleNotices(200)
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      this.handlers.onError(message, true)
      this.finish(message)
    } finally {
      this.reconnecting = false
    }
  }

  private async reconnect(_reason: string): Promise<void> {
    if (this.reconnecting || this.finalized || this.closing) {
      return
    }

    this.reconnecting = true
    this.phase = 'reconnecting'
    this.clearGoAway()
    this.turnOpen = false
    this.setUserSpeaking(false)
    this.flushPlayback()

    try {
      for (let attempt = 1; attempt <= RECONNECT_ATTEMPTS && !this.finalized && !this.closing; attempt += 1) {
        const handle = this.resumeHandle

        try {
          await this.connectSession(handle ? { resumeHandle: handle } : { history: this.carryOverHistory() })

          if (this.finalized || this.closing) {
            return
          }

          this.phase = 'live'
          this.turnOpen = false

          if (this.pendingNotices.length > 0) {
            this.scheduleNotices(200)
          }

          return
        } catch {
          // If a resumption handle failed, fall back to a fresh session with carry-over history.
          if (handle) {
            this.resumeHandle = ''
          }

          if (attempt < RECONNECT_ATTEMPTS && !this.finalized && !this.closing) {
            await new Promise<void>(resolve => globalThis.setTimeout(resolve, 600 * attempt))
          }
        }
      }

      if (!this.finalized && !this.closing) {
        this.finish('connection_lost')
      }
    } finally {
      this.reconnecting = false
    }
  }

  // ── Quiet-moment notice scheduling ──────────────────────────────────────────────────────────

  private queueNotice(text: string, ignoreUserBusy = false): void {
    if (this.finalized || this.closing) {
      return
    }

    if (this.pendingNotices.length === 0) {
      this.noticesSince = Date.now()
    }

    this.pendingNotices.push({ ignoreUserBusy, text })
    this.scheduleNotices(0)
  }

  private scheduleNotices(delayMs: number): void {
    if (this.noticeTimer !== null) {
      globalThis.clearTimeout(this.noticeTimer)
      this.noticeTimer = null
    }

    if (this.pendingNotices.length === 0 || this.finalized || this.closing) {
      return
    }

    this.noticeTimer = globalThis.setTimeout(() => this.flushNotices(), delayMs)
  }

  private flushNotices(): void {
    this.noticeTimer = null

    if (this.pendingNotices.length === 0 || this.phase !== 'live' || this.finalized || this.closing) {
      return
    }

    const now = Date.now()
    const modelBusy = this.turnOpen || this.playing.size > 0 || now - this.lastModelAudioAt < 600
    const ignoreUserBusy = this.pendingNotices.some(entry => entry.ignoreUserBusy)
    const userBusy =
      !ignoreUserBusy &&
      now - this.noticesSince < NOTICE_USER_WAIT_MAX_MS &&
      (this.userSpeaking || now - this.lastUserVoiceAt < 900)

    if (modelBusy || userBusy) {
      this.scheduleNotices(500)

      return
    }

    const queued = this.pendingNotices.slice()
    const text = queued.map(entry => entry.text).join('\n\n')

    let sent = false

    try {
      sent = this.send({ realtimeInput: { text } })
    } catch {
      sent = false
    }

    if (!sent) {
      this.scheduleNotices(500)

      return
    }

    this.pendingNotices.splice(0, queued.length)
  }

  // ── Public VoiceLiveTransport commands ──────────────────────────────────────────────────────

  /** Quiet progress update for Gemini ("Hermes is running the tests…"). */
  think(_delegationId: null | string, content: string): void {
    const text = content.replace(/\s+/g, ' ').trim().slice(0, APPEND_CHAR_LIMIT)

    if (text) {
      this.queueNotice(`[Hermes status] ${text}`)
    }
  }

  /** A result Gemini should paraphrase aloud once there is a quiet moment. */
  speak(_delegationId: null | string, content: string): void {
    const chunks = chunkForCommentary(content)

    if (chunks.length === 0) {
      return
    }

    for (const chunk of chunks) {
      this.queueNotice(`[Hermes reply] ${chunk}`)
    }
  }

  /** Steer Gemini mid-conversation (e.g. "The user has finished speaking. Respond now."). */
  instruct(content: string): void {
    const text = content.replace(/\s+/g, ' ').trim().slice(0, APPEND_CHAR_LIMIT)

    if (text) {
      this.queueNotice(`[System] ${text}`, true)
    }
  }

  setMuted(muted: boolean): void {
    this.muted = muted

    for (const track of this.micStream?.getAudioTracks() ?? []) {
      track.enabled = !muted
    }

    if (muted) {
      this.send({ realtimeInput: { audioStreamEnd: true } })
    }
  }

  close(): void {
    if (this.finalized) {
      return
    }

    this.closing = true
    this.finish('close_requested')
  }

  private cleanupMediaAndTimers(): void {
    this.clearGoAway()

    if (this.noticeTimer !== null) {
      globalThis.clearTimeout(this.noticeTimer)
      this.noticeTimer = null
    }

    if (this.userSpeakingTimer !== null) {
      globalThis.clearTimeout(this.userSpeakingTimer)
      this.userSpeakingTimer = null
    }

    this.pendingNotices.length = 0
    this.userSpeaking = false
    this.turnOpen = false
    this.stopMic()
    this.flushPlayback()
    this.outGain?.disconnect()
    void this.outCtx?.close().catch(() => undefined)
    this.outGain = null
    this.outCtx = null
  }

  private finish(reason: string): void {
    if (this.finalized) {
      return
    }

    this.finalized = true
    this.phase = 'closed'
    const usageSeconds = this.startedAt > 0 ? (Date.now() - this.startedAt) / 1_000 : null
    const socket = this.ws
    this.ws = null
    this.cleanupMediaAndTimers()
    this.closeSocketQuietly(socket, 1000, 'closed')
    this.handlers.onClosed(reason, usageSeconds)
  }
}
