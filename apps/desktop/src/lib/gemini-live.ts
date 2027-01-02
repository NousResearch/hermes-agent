import type { OwnerScope } from '@/api/client'

import { GeminiCaptionFilter } from './gemini-live-captions'
import { base64FromBytes, bytesFromBase64, float32ToPcm16, resampleLinear } from './live-pcm'
import { fadeGain, pcm16ToFloat32, PcmPlayer } from './pcm-player'
import { openVoiceMicrophone } from './voice-input-device'
import {
  chunkForCommentary,
  greetingInstruction,
  keepFragment,
  type LiveHistoryMessage,
  type LiveTranscriptFragment,
  progressInstruction,
  transcriptWindow,
  type VoiceLiveHandlers,
  type VoiceLiveTransport,
  wrapUpInstruction
} from './voice-live'
import { mintLiveGrant, takeLiveGrant } from './voice-live-grant'
import { followVoiceMicrophone } from './voice-mic-follow'
import { type EchoFilter, openEchoFilter } from './voice-reference-aec'
import { openTalkOverTap, TalkOverHold, type TalkOverTap } from './voice-talk-over'

/**
 * Gemini Live voice chat: full-duplex native-audio voice frontend over the
 * Gemini Live WebSocket API that DELEGATES real work to Hermes.
 *
 * The Hermes gateway mints a short-lived single-use ephemeral token via
 * `POST /api/audio/voice-live/session` (engine `gemini-live`; prewarmed by
 * `voice-live-grant.ts`) (the user's Gemini API key never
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
// A spoken notice is answered by a model turn that starts a beat later; a second notice sent before
// it starts interrupts it. Bounded so a reply that never comes cannot strand the queue.
const NOTICE_REPLY_START_MAX_MS = 3_000
const APPEND_CHAR_LIMIT = 1_400
const FALLBACK_MODEL = 'gemini-2.5-flash-native-audio-latest'
const MIC_WORKLET_NAME = 'hermes-gemini-mic-capture'
const INITIAL_NOISE_FLOOR = 0.01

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

interface GeminiSessionResponse extends Record<string, unknown> {
  ok: boolean
  greeting?: string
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

interface PendingNotice {
  text: string
  ignoreUserBusy: boolean
  /** What Gemini says for it reads out text Hermes handed over (its answer). */
  relayed?: boolean
  /** Background context (`clientContent`, `turnComplete: false`): read later, never spoken on arrival. */
  silent: boolean
}

interface CloseClassification {
  final: boolean
  quota: boolean
  message: string
}

const STALE_RESULT_NOTE =
  "Stop reading that result: it was produced before the user's latest change and does not include it. " +
  'Never say it was updated. The updated result follows when Hermes finishes.'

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
  /** The socket still waiting on `setupComplete`; `finish()` closes it so the connect settles. */
  private handshakeSocket: null | WebSocket = null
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
  private firstGrant: null | Promise<GeminiSessionResponse> = null
  /** `voice.greeting` is said once, on the first connect (never on a reconnect). */
  private greeted = false

  // Audio capture
  private micStream: null | MediaStream = null
  private unfollowMic: (() => void) | null = null
  private micCtx: null | AudioContext = null
  private micSource: null | MediaStreamAudioSourceNode = null
  /** What is sent to Gemini is read behind this: the microphone without Gemini's own voice. */
  private micEcho: EchoFilter | null = null
  private micWorkletNode: null | AudioWorkletNode = null
  private micScriptNode: null | ScriptProcessorNode = null
  private micSink: null | GainNode = null
  /** Reads the user talking over the voice off an uncancelled twin of the mic (voice-talk-over). */
  private talkOverTap: null | TalkOverTap = null

  // Audio playback
  private outCtx: null | AudioContext = null
  private outGain: null | GainNode = null
  private player: null | PcmPlayer = null
  /** [start, end) of each scheduled chunk, play-context seconds: when audio really sounds. */
  private spans: Array<[number, number]> = []
  /** The voice silenced in place the moment the user talks over it; Gemini's `interrupted` (or
   *  TALK_OVER_CONFIRM_MS without one, a cough) ends it. */
  private readonly talkOver = new TalkOverHold(silenced => {
    if (this.outCtx && this.outGain) {
      fadeGain(this.outCtx, this.outGain, silenced ? 0 : 1)
    }
  })
  private modelSpeaking = false
  private lastModelAudioAt = 0

  // Turn / speaking tracking
  private turnOpen = false
  private userSpeaking = false
  private userSpeakingTimer: null | ReturnType<typeof setTimeout> = null
  private lastUserVoiceAt = 0
  private noiseFloor = INITIAL_NOISE_FLOOR

  // Deferred goAway rotation
  private goAwayPending = false
  private goAwayTimer: null | ReturnType<typeof setTimeout> = null

  // Quiet-moment update queue
  private readonly pendingNotices: PendingNotice[] = []
  private noticesSince = 0
  private noticeTimer: null | ReturnType<typeof setTimeout> = null

  // Transcript & tool cancellations
  private transcript: LiveTranscriptFragment[] = []
  /** The model turn in progress answers a relayed notice: it reads out Hermes' text. */
  private relaying = false
  /** The relayed reply's turn is complete but its scheduled audio is still playing. */
  private relayPlaying = false
  /** When that notice went out: Gemini transcribes the user late, so only a transcript of words the
   *  mic heard after it (`lastUserVoiceAt`) is new speech that ends the reading. */
  private relayedAt = 0
  /** A spoken notice went out and its model turn has not started yet. */
  private noticeReplyPending = false
  /** Output transcription cleaned of leaked tool-call text (gemini-live-captions). */
  private readonly captions = new GeminiCaptionFilter()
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

  /** Recent conversation, oldest first (see `transcriptWindow`). */
  contextWindow(): LiveTranscriptFragment[] {
    return transcriptWindow(this.transcript)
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
    // Mint while the mic opens: the two waits overlap instead of adding up.
    this.firstGrant = takeLiveGrant<GeminiSessionResponse>('gemini-live', this.owner, history)
    this.firstGrant.catch(() => undefined)

    try {
      await this.startMic()

      if (this.abandoned) {
        this.cleanupMediaAndTimers()

        return
      }

      await this.connectWithInitialQuotaFallback()

      if (this.abandoned) {
        this.dropLateConnection()

        return
      }

      this.phase = 'live'
    } catch (error) {
      this.dropLateConnection()

      // A hangup mid-connect already reported the close; its handshake error is noise.
      if (this.finalized) {
        return
      }

      this.phase = 'idle'

      throw error
    }
  }

  /** Hung up (or unmounting) while an await was in flight: nothing may go live after it. */
  private get abandoned(): boolean {
    return this.finalized || this.closing
  }

  /** Release whatever a connect step opened after `finish()` already ran its cleanup. */
  private dropLateConnection(): void {
    this.cleanupMediaAndTimers()
    this.closeSocketQuietly(this.ws)
    this.ws = null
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

    // The first connect of a call takes the grant prewarmed (or minted in parallel with the mic);
    // reconnects and quota fallbacks change the setup, so they mint their own.
    const first = this.firstGrant
    this.firstGrant = null
    const plain = !options.resumeHandle && !options.model && !this.noSearch

    const response =
      first && plain
        ? await first
        : await mintLiveGrant<GeminiSessionResponse>('gemini-live', this.owner, body)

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

    if (this.abandoned) {
      throw new Error('Gemini Live call closed while connecting.')
    }

    this.model = minted.model
    this.voice = minted.voice

    if (!this.sessionId || !minted.resumed) {
      this.sessionId = `gemini_${Date.now()}`
    }

    this.captions.reset()
    await this.openSocket(minted)
    const greeting = typeof minted.greeting === 'string' ? minted.greeting.trim() : ''

    if (greeting && !this.greeted) {
      this.greeted = true
      this.queueNotice(`[System] ${greetingInstruction(greeting)}`, true)
    }
  }

  private openSocket(minted: { model: string; token: string; ws_url: string }): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      const gen = (this.wsGen += 1)
      const url = `${minted.ws_url}?access_token=${encodeURIComponent(minted.token)}`
      const socket = new WebSocket(url)
      socket.binaryType = 'arraybuffer'
      this.handshakeSocket = socket
      let ready = false
      let settled = false

      const finishReject = (err: Error) => {
        if (this.handshakeSocket === socket) {
          this.handshakeSocket = null
        }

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
          globalThis.clearTimeout(setupTimer)

          if (this.abandoned) {
            this.closeSocketQuietly(socket, 1000, 'closed')
            finishReject(new Error('Gemini Live call closed while connecting.'))

            return
          }

          ready = true

          if (this.handshakeSocket === socket) {
            this.handshakeSocket = null
          }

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
    const audio = { autoGainControl: true, channelCount: 1, echoCancellation: true, noiseSuppression: true }
    this.micStream = await openVoiceMicrophone(audio)

    // start() stops this stream; building the capture graph for a dead call is wasted work.
    if (this.abandoned) {
      return
    }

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
    this.micEcho = openEchoFilter(this.micCtx)
    this.micSource.connect(this.micEcho.input)
    const heard = this.micEcho.output
    this.micSink = this.micCtx.createGain()
    this.micSink.gain.value = 0

    const attachedWorklet = await this.tryAttachWorklet(this.micCtx, heard, this.micSink)

    if (!attachedWorklet) {
      this.attachScriptProcessor(this.micCtx, heard, this.micSink)
    }

    this.micSink.connect(this.micCtx.destination)
    const stream = this.micStream

    if (!stream) {
      return
    }

    this.listenTo(stream)
    this.unfollowMic = followVoiceMicrophone({ adopt: next => this.switchMic(next), audio, stream })
  }

  /** Another microphone feeds the same capture graph: the call never notices. */
  private switchMic(next: MediaStream): void {
    const source = this.micCtx?.createMediaStreamSource(next) ?? null
    this.micSource?.disconnect()
    this.micSource = source

    if (this.micEcho) {
      source?.connect(this.micEcho.input)
    }

    this.micStream = next
    // How loud the room is differs per microphone: learn it again.
    this.noiseFloor = INITIAL_NOISE_FLOOR
    this.listenTo(next)
  }

  /** The level meter and the talk-over detector read `stream` from now on. */
  private listenTo(stream: MediaStream): void {
    this.handlers.onMicStream?.(stream)
    this.talkOverTap?.close()
    this.talkOverTap = null
    const io = {
      muted: () => this.muted,
      onTalkOver: () => this.talkOver.heard(),
      voiceAudible: () => this.voiceAudible()
    }
    void openTalkOverTap(stream, io).then(tap => {
      // The mic closed (hangup) or changed while the twin opened.
      if (this.micStream !== stream) {
        tap?.close()
      } else {
        this.talkOverTap = tap
      }
    })
  }

  private async tryAttachWorklet(
    ctx: AudioContext,
    source: AudioNode,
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

  private attachScriptProcessor(ctx: AudioContext, source: AudioNode, sink: GainNode): void {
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
    this.unfollowMic?.()
    this.unfollowMic = null
    this.talkOverTap?.close()
    this.talkOverTap = null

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
      this.micEcho?.stop()
      this.micSink?.disconnect()
    } catch {
      // nodes already torn down
    }

    this.micStream?.getTracks().forEach(track => track.stop())
    void this.micCtx?.close().catch(() => undefined)
    this.micWorkletNode = null
    this.micScriptNode = null
    this.micSource = null
    this.micEcho = null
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
    this.player = new PcmPlayer(this.outCtx, this.outGain, () => this.playbackDrained())

    return this.outCtx
  }

  private playPcm(base64: string): void {
    const ctx = this.ensureOutput()
    this.lastModelAudioAt = Date.now()
    this.receivedModelAudio = true

    if (!ctx || !this.player) {
      if (!this.modelSpeaking) {
        this.modelSpeaking = true
        this.handlers.onSpeakingChange?.(true)
      }

      return
    }

    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => undefined)
    }

    const played = this.player.play(pcm16ToFloat32(bytesFromBase64(base64)), OUTPUT_SAMPLE_RATE)

    if (!played) {
      return
    }

    this.spans = this.spans.filter(([, end]) => end > ctx.currentTime)
    this.spans.push([played.at, played.end])

    if (!this.modelSpeaking) {
      this.modelSpeaking = true
      this.handlers.onSpeakingChange?.(true)
    }
  }

  private playbackDrained(): void {
    this.relayPlaying = false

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

  private flushPlayback(): void {
    this.player?.stop()
    this.relayPlaying = false
    this.spans = []
    this.talkOver.release()

    if (this.modelSpeaking) {
      this.modelSpeaking = false
      this.handlers.onSpeakingChange?.(false)
    }
  }

  /** Gemini's audio is coming out right now: a chunk has started and not ended, and it is not
   *  silenced. Scheduled-ahead audio and gaps between replies are silence; read as the voice
   *  playing, they would teach the echo route there is no echo path. */
  private voiceAudible(): boolean {
    const now = this.outCtx?.currentTime ?? 0

    return !this.talkOver.silenced && this.spans.some(([at, end]) => at <= now && now < end)
  }

  // ── Frame handling ──────────────────────────────────────────────────────────────────────────

  private setUserSpeaking(speaking: boolean): void {
    if (this.userSpeakingTimer !== null) {
      globalThis.clearTimeout(this.userSpeakingTimer)
      this.userSpeakingTimer = null
    }

    if (this.userSpeaking !== speaking) {
      this.handlers.onUserSpeaking?.(speaking)
    }

    this.userSpeaking = speaking

    if (speaking) {
      this.userSpeakingTimer = globalThis.setTimeout(() => {
        this.userSpeakingTimer = null
        this.userSpeaking = false
        this.handlers.onUserSpeaking?.(false)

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
      text,
      ...(speaker === 'assistant' && this.relaying ? { relayed: true as const } : {})
    }

    keepFragment(this.transcript, fragment)

    this.handlers.onTranscript?.(fragment)
  }

  private nextDelegationId(): string {
    this.delegationCounter += 1

    return `gemini_del_${this.delegationCounter}`
  }

  // Hand-off receipts are SILENT: the model already said its short acknowledgement, and the
  // default WHEN_IDLE scheduling makes it take an extra turn on the receipt itself, which it fills
  // with a spoken "<no speech>" token, a repeated waiting line, or an invented answer before
  // Hermes' result arrives. `scheduling` is a top-level FunctionResponse field, not a `response`
  // payload key (nesting it inside `response` is ignored and falls back to WHEN_IDLE).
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
            functionResponses: [{ id: callId, name: call.name, response: { status: 'working' }, scheduling: 'SILENT' }]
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
            functionResponses: [{ id: callId, name: call.name, response: { status: 'steered' }, scheduling: 'SILENT' }]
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
            functionResponses: [
              { id: callId, name: call.name, response: { status: 'cancelled' }, scheduling: 'SILENT' }
            ]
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

    if (frame.serverContent) {
      this.handleServerContent(frame.serverContent)
    }
  }

  private handleServerContent(content: NonNullable<GeminiServerFrame['serverContent']>): void {
    if (content.interrupted) {
      this.flushPlayback()
      this.turnOpen = false
      this.relaying = false
      this.captions.reset()

      if (this.goAwayPending) {
        void this.runDeferredGoAway()
      }
    }

    if (content.inputTranscription?.text) {
      if (this.lastUserVoiceAt > this.relayedAt) {
        this.relaying = false
      }

      this.setUserSpeaking(true)
      this.pushTranscript('user', content.inputTranscription.text)
    }

    const audio = (content.modelTurn?.parts ?? []).filter(
      part => part.inlineData?.data && (part.inlineData.mimeType ?? '').startsWith('audio/pcm')
    )

    if (content.interrupted || content.turnComplete || content.modelTurn?.parts) {
      this.noticeReplyPending = false
    }

    if (content.modelTurn?.parts) {
      this.turnOpen = true
      this.setUserSpeaking(false)
      audio.forEach(part => this.playPcm(part.inlineData?.data ?? ''))
    }

    const chunk = content.outputTranscription?.text
    const spoken = (chunk ? this.captions.push(chunk, audio.length > 0) : '') + (content.turnComplete ? this.captions.end() : '')

    if (spoken) {
      this.pushTranscript('assistant', spoken)
    }

    if (content.turnComplete) {
      this.player?.endReply()
      this.relayPlaying = this.relaying && Boolean(this.player?.active)
      this.completeModelTurn()
      this.relaying = false
    }
  }

  private completeModelTurn(): void {
    this.turnOpen = false
    this.setUserSpeaking(false)

    if (!this.player?.active && this.modelSpeaking) {
      this.modelSpeaking = false
      this.handlers.onSpeakingChange?.(false)
    }

    if (this.goAwayPending && !this.player?.active) {
      void this.runDeferredGoAway()
    } else {
      this.scheduleNotices(this.player?.active ? 0 : 350)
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

    if (!this.turnOpen && !this.player?.active) {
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

    // The gateway keeps a turn's first 600 characters (`history_brief`): send the newest 600.
    const newest = (text: string) => Array.from(text.replace(/\s+/g, ' ').trim()).slice(-600).join('')

    const cleaned = turns
      .map(turn => ({ ...turn, content: [{ ...turn.content[0], text: newest(turn.content[0].text) }] }))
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

  private queueNotice(text: string, ignoreUserBusy = false, silent = false, relayed = false): void {
    if (this.finalized || this.closing) {
      return
    }

    if (this.pendingNotices.length === 0) {
      this.noticesSince = Date.now()
    }

    // Only the newest status matters: an older one still queued is stale.
    if (silent) {
      const stale = this.pendingNotices.findIndex(entry => entry.silent)

      if (stale >= 0) {
        this.pendingNotices.splice(stale, 1)
      }
    }

    this.pendingNotices.push({ ignoreUserBusy, relayed, silent, text })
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
    const replyStarting = this.noticeReplyPending && now - this.relayedAt < NOTICE_REPLY_START_MAX_MS
    const modelBusy = replyStarting || this.turnOpen || Boolean(this.player?.active) || now - this.lastModelAudioAt < 600
    const ignoreUserBusy = this.pendingNotices.some(entry => entry.ignoreUserBusy)
    const userBusy =
      !ignoreUserBusy &&
      now - this.noticesSince < NOTICE_USER_WAIT_MAX_MS &&
      (this.userSpeaking || now - this.lastUserVoiceAt < 900)

    if (modelBusy || userBusy) {
      this.scheduleNotices(500)

      return
    }

    const notices = this.pendingNotices.splice(0, this.pendingNotices.length)
    const context = notices.filter(entry => entry.silent).map(entry => entry.text)
    const text = notices
      .filter(entry => !entry.silent)
      .map(entry => entry.text)
      .join('\n\n')

    // Context first, so a result spoken right after it already knows the latest status.
    if (context.length > 0) {
      this.send({
        clientContent: { turnComplete: false, turns: [{ parts: [{ text: context.join('\n') }], role: 'user' }] }
      })
    }

    if (text) {
      this.relaying = notices.some(entry => entry.relayed)
      this.relayedAt = now
      this.noticeReplyPending = true
      this.send({ realtimeInput: { text } })
    }
  }

  // ── Public VoiceLiveTransport commands ──────────────────────────────────────────────────────

  /** Quiet progress, so Gemini can answer "how's it going?". Not `realtimeInput` text: that starts a
   *  model turn, which Gemini filled with a spoken "<no speech>" token or a guessed result. A
   *  `clientContent` turn with `turnComplete: false` is appended to the context without asking for a
   *  response (https://ai.google.dev/gemini-api/docs/live-session#context-updates); it interrupts a
   *  generation in progress, so it waits for a quiet moment like every other notice. */
  think(_delegationId: null | string, content: string): void {
    const text = content.replace(/\s+/g, ' ').trim().slice(0, APPEND_CHAR_LIMIT)

    if (text) {
      this.queueNotice(`[Task status] ${text}`, false, true)
    }
  }

  /** A result Gemini says aloud, word for word, once there is a quiet moment. */
  speak(_delegationId: null | string, content: string): void {
    const chunks = chunkForCommentary(content)

    if (chunks.length === 0) {
      return
    }

    for (const chunk of chunks) {
      this.queueNotice(`[Task result] ${chunk}`, false, false, true)
    }
  }

  progress(_delegationId: null | string, note: null | string): void {
    this.instruct(progressInstruction(note))
  }

  /** The request was replaced (a steer, a newer request, a cancel). Its result still waiting for a
   *  quiet moment is dropped: read after the user's change, Gemini claimed it reflected the change
   *  ("I've updated it to Rome") while reading the old numbers. One already being read is cut: its
   *  scheduled audio stops, and a context note (it interrupts the generation) says it predates the
   *  change. */
  dropQueuedSpeech(): void {
    const kept = this.pendingNotices.filter(entry => !entry.relayed)
    this.pendingNotices.splice(0, this.pendingNotices.length, ...kept)
    const reading = this.relaying && (this.turnOpen || this.noticeReplyPending)

    if (reading || this.relayPlaying) {
      this.relaying = false
      this.noticeReplyPending = false
      this.flushPlayback()
      this.send({
        clientContent: {
          turnComplete: false,
          turns: [{ parts: [{ text: `[Task status] ${STALE_RESULT_NOTE}` }], role: 'user' }]
        }
      })
    }
  }

  /** The close of a long answer, in Gemini's words but restating Hermes' answer. */
  wrapUp(_delegationId: null | string, fullAnswer: string, remainingItems: number): void {
    const text = wrapUpInstruction(fullAnswer, remainingItems).replace(/\s+/g, ' ').trim().slice(0, APPEND_CHAR_LIMIT)

    this.queueNotice(`[System] ${text}`, true, false, true)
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
    this.player?.close()
    this.player = null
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
    const handshake = this.handshakeSocket
    this.ws = null
    this.handshakeSocket = null
    this.cleanupMediaAndTimers()
    this.closeSocketQuietly(socket, 1000, 'closed')
    this.closeSocketQuietly(handshake, 1000, 'closed')
    this.handlers.onClosed(reason, usageSeconds)
  }
}
