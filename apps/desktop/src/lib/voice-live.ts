import { type FreshReadOption, type OwnerScope, ownerScoped } from '@/api/client'
import { hermesApi } from '@/hermes'

/**
 * GPT-Live voice chat: the full-duplex voice frontend that DELEGATES to Hermes.
 *
 * `voice.voice_chat_mode: gpt-live` swaps the chained mic → STT → turn → TTS
 * loop for one OpenAI voice model (`gpt-live-1`) that listens and speaks at
 * the same time over WebRTC and has no tools of its own. Whenever the user
 * asks for real work it emits `session.delegation.created`; the desktop turns
 * that into an ordinary Hermes turn on the open session and streams the reply
 * back with `session.commentary.append`, which the voice paraphrases aloud.
 * Hermes keeps every capability — model choice, tools, memory, approvals.
 *
 * This module owns the GPT-Live transport only: session creation via the
 * gateway (the OpenAI key never reaches the renderer), the RTCPeerConnection,
 * the `oai-events` data channel, transcript accumulation and the command
 * surface the conversation hook drives. Vendor contract:
 * https://developers.openai.com/api/docs/guides/live-delegation
 *
 * It is also the transport-neutral seam. `LiveVoiceTransport` is the surface
 * the conversation hook drives, `VoiceLiveHandlers` what a transport reports
 * back, and `VoiceLiveStatus.engines` which engines the backend offers. GPT-Live
 * streams Hermes' reply while it is produced (`streamsReplies`); an engine
 * with no such channel (Gemini Live) gets one `deliverResult` when the turn
 * settles. `lib/live-voice-transport.ts` maps an engine to its constructor.
 */

export type VoiceChatMode = 'chained' | 'gemini-live' | 'gpt-live'

/** A full-duplex engine: every chat mode except the chained mic → STT → TTS loop. */
export type LiveVoiceEngine = Exclude<VoiceChatMode, 'chained'>

export interface VoiceLiveEngineStatus {
  available: boolean
  reason: null | string
  model: string
  voice: string
  /** Gemini Live only. */
  thinkingLevel?: string
}

export interface VoiceLiveStatus {
  mode: VoiceChatMode
  /** The top-level fields mirror GPT-Live only (older clients read them); read
   *  an engine's own availability through `liveEngineStatus`. */
  available: boolean
  reason: null | string
  model: string
  voice: string
  /** Engines this backend offers. A backend that predates Gemini Live reports
   *  only `gpt-live`, so an absent engine means "not offered". */
  engines: Partial<Record<LiveVoiceEngine, VoiceLiveEngineStatus>>
}

/** Env vars that make a live engine available; saving or clearing one of them
 *  invalidates the cached status (`noteVoiceLiveKeyWritten`). */
export const VOICE_LIVE_KEY_ENV_VARS: readonly string[] = [
  'GEMINI_LIVE_API_KEY',
  'GEMINI_API_KEY',
  'GOOGLE_API_KEY',
  'OPENAI_API_KEY',
  'VOICE_TOOLS_OPENAI_KEY'
]

export interface LiveHistoryMessage {
  type: 'message'
  role: 'assistant' | 'developer' | 'user'
  content: Array<{ type: 'input_text' | 'output_text'; text: string }>
}

interface LiveServerEvent {
  type: string
  event_id?: string
  client_event_id?: string
  delta?: string
  start_ms?: number
  end_ms?: number
  delegation?: { id: string; type: string; target: string }
  error?: { type?: string; code?: null | string; message?: string; client_event_id?: string }
  usage?: { seconds?: number }
  reason?: string
  session?: { id: string }
}

export interface LiveTranscriptFragment {
  speaker: 'assistant' | 'user'
  text: string
  startMs: number
  endMs: number
}

export interface VoiceLiveHandlers {
  /** The live model asked the backend (Hermes) for help. `context` is the recent
   *  transcript window, newest last. GPT-Live's delegation carries no text;
   *  Gemini's function call carries the model's own `request` wording. */
  onDelegation: (delegationId: string, context: LiveTranscriptFragment[], request?: string) => void
  /** Vendor-side error. `fatal` when the session is gone. */
  onError: (message: string, fatal: boolean) => void
  /** `session.closed` arrived (or the transport dropped without it). */
  onClosed: (reason: string, usageSeconds: null | number) => void
  /** Transcript deltas, for captions / live UI. */
  onTranscript?: (fragment: LiveTranscriptFragment) => void
  /** Assistant audio output level hint: the remote track is speaking. */
  onSpeakingChange?: (speaking: boolean) => void
  /** The system suspended audio and only a tap can resume it (iOS lifecycle). */
  onNeedsResume?: (needed: boolean) => void
  /** The model is working (thinking, or holding a reply until Hermes answers). */
  onModelBusy?: (busy: boolean) => void
  /** The audio lifecycle paused the session (backgrounded tab, call, lock). */
  onPausedChange?: (paused: boolean) => void
}

/** What the conversation hook drives, independent of the engine behind it. */
export interface LiveVoiceTransport {
  /** GPT-Live true: the hook streams `speak()` chunks as Hermes answers. Gemini
   *  false: it has no commentary channel, so one `deliverResult` at settle. */
  readonly streamsReplies: boolean
  readonly activeDelegationId: null | string
  /** Resolves only once audio flows both ways. */
  start(history: LiveHistoryMessage[]): Promise<void>
  close(): void
  setMuted(muted: boolean): void
  /** Gemini: UI-only, nothing goes on the wire. */
  think(delegationId: null | string, content: string): void
  /** Gemini: nothing goes on the wire; partial chunks are never streamed. */
  speak(delegationId: null | string, content: string): void
  /** GPT-Live: no-op. Gemini: the one ack of its function call (running | failed). */
  acceptDelegation(delegationId: string, accepted: boolean): void
  /** Gemini only: the recent transcript re-read when a queued submit actually starts (empty if none). */
  beginDelegation?(delegationId: string): LiveTranscriptFragment[]
  /** GPT-Live: no-op, the reply was already streamed. Gemini: the result as one
   *  text turn, delivered once per id when the model is idle. */
  deliverResult(delegationId: string, text: string): void
  /** GPT-Live: the "respond now" nudge. Gemini: ends the mic stream and flushes playback. */
  stopTurn(): void
  /** Gemini only: manual Interrupt. */
  interrupt?(): void
  /** Gemini only: lets the speaker interrupt a reply (off ⇒ half-duplex echo gate). */
  setSpeakerBargeIn?(allowed: boolean): void
  /** Tap-to-resume; runs inside the tap so the browser accepts the audio start. */
  resume(): void
}

const CLOSE_TIMEOUT_MS = 15_000
const ICE_GATHER_TIMEOUT_MS = 10_000
// Vendor cap: 500 tokens per append. ~4 chars/token, keep headroom.
const APPEND_CHAR_LIMIT = 1_400
// How much conversation the backend receives per delegation.
const CONTEXT_WINDOW_MS = 5 * 60_000
const CONTEXT_MAX_FRAGMENTS = 80

const LIVE_ENGINES: readonly LiveVoiceEngine[] = ['gpt-live', 'gemini-live']

interface VoiceLiveEngineWire {
  available?: boolean
  model?: string
  reason?: null | string
  thinking_level?: string
  voice?: string
}

interface VoiceLiveStatusWire extends VoiceLiveEngineWire {
  engines?: Partial<Record<LiveVoiceEngine, VoiceLiveEngineWire>>
  mode?: string
  ok: boolean
}

function parseEngineStatus(wire: VoiceLiveEngineWire): VoiceLiveEngineStatus {
  return {
    available: Boolean(wire.available),
    model: wire.model ?? '',
    reason: wire.reason ?? null,
    ...(wire.thinking_level ? { thinkingLevel: wire.thinking_level } : {}),
    voice: wire.voice ?? ''
  }
}

function parseEngines(response: VoiceLiveStatusWire): VoiceLiveStatus['engines'] {
  // No `engines` block: a backend that predates Gemini Live, whose legacy
  // top-level fields describe GPT-Live alone.
  const wires: Partial<Record<LiveVoiceEngine, VoiceLiveEngineWire>> = response.engines ?? { 'gpt-live': response }
  const engines: VoiceLiveStatus['engines'] = {}

  for (const engine of LIVE_ENGINES) {
    const wire = wires[engine]

    if (wire) {
      engines[engine] = parseEngineStatus(wire)
    }
  }

  return engines
}

/** `owner` pins the probe to a chat owner's (connection, profile) so a Bot
 *  tile mounts the engine its own profile selected; omitted → the active scope. */
export async function fetchVoiceLiveStatus(
  owner?: null | OwnerScope,
  { fresh }: FreshReadOption = {}
): Promise<null | VoiceLiveStatus> {
  try {
    const response = await hermesApi<VoiceLiveStatusWire>({
      ...ownerScoped(owner ?? undefined),
      fresh,
      path: '/api/audio/voice-live/status'
    })

    if (!response?.ok) {
      return null
    }

    return {
      available: Boolean(response.available),
      engines: parseEngines(response),
      mode: LIVE_ENGINES.find(engine => engine === response.mode) ?? 'chained',
      model: response.model ?? '',
      reason: response.reason ?? null,
      voice: response.voice ?? ''
    }
  } catch {
    // Older backend without the endpoint → chained.
    return null
  }
}

export function liveEngineStatus(status: null | VoiceLiveStatus, engine: LiveVoiceEngine): null | VoiceLiveEngineStatus {
  return status?.engines[engine] ?? null
}

/** Split a reply into append-sized chunks on sentence boundaries. */
export function chunkForCommentary(text: string, limit = APPEND_CHAR_LIMIT): string[] {
  const clean = text.replace(/\s+/g, ' ').trim()

  if (!clean) {
    return []
  }

  if (clean.length <= limit) {
    return [clean]
  }

  const chunks: string[] = []
  let current = ''

  for (const sentence of clean.split(/(?<=[.!?])\s+/)) {
    if (sentence.length > limit) {
      if (current) {
        chunks.push(current)
        current = ''
      }

      for (let index = 0; index < sentence.length; index += limit) {
        chunks.push(sentence.slice(index, index + limit))
      }

      continue
    }

    const candidate = current ? `${current} ${sentence}` : sentence

    if (candidate.length > limit) {
      chunks.push(current)
      current = sentence
    } else {
      current = candidate
    }
  }

  if (current) {
    chunks.push(current)
  }

  return chunks
}

/** Seed history for a new Live session from the chat transcript (text turns only). */
export function toLiveHistory(
  turns: Array<{ role: 'assistant' | 'user'; text: string }>,
  maxMessages = 24,
  maxChars = 6_000
): LiveHistoryMessage[] {
  const out: LiveHistoryMessage[] = []
  let budget = maxChars

  for (const turn of [...turns].reverse()) {
    const text = turn.text.replace(/\s+/g, ' ').trim().slice(0, 1_200)

    if (!text) {
      continue
    }

    if (out.length >= maxMessages || budget - text.length < 0) {
      break
    }

    budget -= text.length
    out.unshift({
      content: [{ text, type: turn.role === 'assistant' ? 'output_text' : 'input_text' }],
      role: turn.role,
      type: 'message'
    })
  }

  return out
}

async function waitForIceGathering(connection: RTCPeerConnection): Promise<void> {
  if (connection.iceGatheringState === 'complete') {
    return
  }

  await new Promise<void>((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      connection.removeEventListener('icegatheringstatechange', onState)
      // Trickle is fine: the vendor answers with the candidates it has.
      resolve()
    }, ICE_GATHER_TIMEOUT_MS)

    function onState() {
      if (connection.iceGatheringState !== 'complete') {
        return
      }

      window.clearTimeout(timeout)
      connection.removeEventListener('icegatheringstatechange', onState)
      resolve()
    }

    connection.addEventListener('icegatheringstatechange', onState)
    connection.addEventListener('connectionstatechange', () => {
      if (connection.connectionState === 'failed') {
        window.clearTimeout(timeout)
        reject(new Error('WebRTC connection failed'))
      }
    })
  })
}

export class VoiceLiveSession implements LiveVoiceTransport {
  readonly audio: HTMLAudioElement
  /** Whose (connection, profile) this session dials; null → the active scope.
   *  A Bot chat runs its GPT-Live session on the Bot's own profile, so the
   *  voice configured there is the voice that answers. */
  private readonly owner: null | OwnerScope
  private readonly handlers: VoiceLiveHandlers
  /** GPT-Live has a commentary channel, so the hook streams Hermes' reply into it. */
  readonly streamsReplies = true
  private peer: null | RTCPeerConnection = null
  private events: null | RTCDataChannel = null
  private microphone: null | MediaStream = null
  private closeTimer: null | number = null
  private finalized = false
  private started = false
  private eventCounter = 0
  private transcript: LiveTranscriptFragment[] = []
  private speakingProbe: null | number = null
  private analyser: null | AnalyserNode = null
  private audioContext: null | AudioContext = null
  private lastSpeaking = false
  sessionId: null | string = null
  /** The delegation currently being answered by Hermes; late results for an
   *  older id are dropped by the conversation hook. */
  activeDelegationId: null | string = null

  constructor(handlers: VoiceLiveHandlers, owner: null | OwnerScope = null) {
    this.handlers = handlers
    this.owner = owner
    this.audio = new Audio()
    this.audio.autoplay = true
  }

  get connected(): boolean {
    return this.started && this.events?.readyState === 'open'
  }

  private nextEventId(prefix: string): string {
    this.eventCounter += 1

    return `${prefix}_${this.eventCounter}`
  }

  private send(event: Record<string, unknown>): boolean {
    if (!this.events || this.events.readyState !== 'open') {
      return false
    }

    this.events.send(JSON.stringify(event))

    return true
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
    if (this.peer) {
      throw new Error('GPT-Live session already started')
    }

    // An insecure origin (a Webapp opened over plain HTTP from another machine) has no
    // mediaDevices. Fail before opening a peer, with the error the recorder's copy maps to
    // "microphone unsupported", instead of a TypeError on the missing API.
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new DOMException('Microphone capture is unavailable here', 'NotSupportedError')
    }

    // Resolved before the first await: a gateway/profile switch while the microphone prompt is
    // open must not move this session's POST (and the history in it) to another backend.
    const scope = ownerScoped(this.owner ?? undefined)
    const connection = new RTCPeerConnection()
    this.peer = connection

    connection.addEventListener('track', event => {
      const stream = new MediaStream([event.track])
      this.audio.srcObject = stream
      void this.audio.play().catch(() => undefined)
      this.armSpeakingProbe(stream)
    })
    connection.addEventListener('connectionstatechange', () => {
      if (connection.connectionState === 'failed' || connection.connectionState === 'disconnected') {
        this.finish('connection_lost', null)
      }
    })

    this.microphone = await navigator.mediaDevices.getUserMedia({
      audio: { autoGainControl: true, echoCancellation: true, noiseSuppression: true }
    })
    this.assertOpen()

    for (const track of this.microphone.getAudioTracks()) {
      connection.addTrack(track, this.microphone)
    }

    // Register the data channel before the offer so its m-line is negotiated.
    const events = connection.createDataChannel('oai-events')
    this.events = events
    events.addEventListener('message', ({ data }) => this.handleEvent(String(data)))
    events.addEventListener('close', () => {
      if (!this.finalized) {
        this.finish('connection_lost', null)
      }
    })

    const offer = await connection.createOffer()
    await connection.setLocalDescription(offer)
    await waitForIceGathering(connection)

    this.assertOpen()

    const sdp = connection.localDescription?.sdp

    if (!sdp) {
      throw new Error('Missing local SDP offer')
    }

    const response = await hermesApi<{
      ok: boolean
      session?: { id: string }
      transport?: { sdp: string; type: string }
    }>({
      ...scope,
      body: { history, sdp },
      method: 'POST',
      path: '/api/audio/voice-live/session',
      timeoutMs: 45_000
    })

    if (!response?.ok || !response.transport?.sdp) {
      throw new Error('GPT-Live session creation failed')
    }

    this.sessionId = response.session?.id ?? null
    await connection.setRemoteDescription({ sdp: response.transport.sdp, type: 'answer' })
  }

  /** A close that lands while start() is awaiting must stop it before it opens anything else or POSTs history. */
  private assertOpen(): void {
    if (this.finalized) {
      this.microphone?.getTracks().forEach(track => track.stop())
      throw new Error('GPT-Live session closed before it started')
    }
  }

  private armSpeakingProbe(stream: MediaStream): void {
    try {
      const context = new AudioContext()
      const source = context.createMediaStreamSource(stream)
      const analyser = context.createAnalyser()
      analyser.fftSize = 512
      source.connect(analyser)
      this.audioContext = context
      this.analyser = analyser
      const buffer = new Uint8Array(analyser.frequencyBinCount)
      let quietFrames = 0

      this.speakingProbe = window.setInterval(() => {
        analyser.getByteTimeDomainData(buffer)
        let peak = 0

        for (const sample of buffer) {
          peak = Math.max(peak, Math.abs(sample - 128))
        }

        const loud = peak > 6
        quietFrames = loud ? 0 : quietFrames + 1
        const speaking = loud || quietFrames < 4

        if (speaking !== this.lastSpeaking) {
          this.lastSpeaking = speaking
          this.handlers.onSpeakingChange?.(speaking)
        }
      }, 100)
    } catch {
      // No analyser → no speaking indicator; the conversation still works.
    }
  }

  private handleEvent(raw: string): void {
    let event: LiveServerEvent

    try {
      event = JSON.parse(raw) as LiveServerEvent
    } catch {
      return
    }

    switch (event.type) {
      case 'session.started':
        this.started = true
        this.sessionId = event.session?.id ?? this.sessionId

        return

      case 'session.input_transcript.delta':
      case 'session.output_transcript.delta': {
        const fragment: LiveTranscriptFragment = {
          endMs: event.end_ms ?? 0,
          speaker: event.type === 'session.input_transcript.delta' ? 'user' : 'assistant',
          startMs: event.start_ms ?? 0,
          text: event.delta ?? ''
        }

        this.transcript.push(fragment)

        if (this.transcript.length > 2_000) {
          this.transcript.splice(0, this.transcript.length - 1_500)
        }

        this.handlers.onTranscript?.(fragment)

        return
      }

      case 'session.delegation.created': {
        const id = event.delegation?.id

        if (id) {
          this.activeDelegationId = id
          this.handlers.onDelegation(id, this.contextWindow())
        }

        return
      }

      case 'error': {
        const code = event.error?.code ?? ''

        // Late appends after our own close are expected noise.
        if (code === 'context_injection_incomplete') {
          return
        }

        this.handlers.onError(event.error?.message ?? 'GPT-Live error', false)

        return
      }

      case 'session.closed':
        this.finish(event.reason ?? 'closed', event.usage?.seconds ?? null)

        return

      default:
        return
    }
  }

  /** Quiet progress for the live model ("Hermes is running the tests…"). */
  think(delegationId: null | string, content: string): void {
    const text = content.replace(/\s+/g, ' ').trim().slice(0, APPEND_CHAR_LIMIT)

    if (text) {
      this.send({
        content: text,
        delegation_id: delegationId,
        event_id: this.nextEventId('think'),
        type: 'session.thinking.append'
      })
    }
  }

  /** A result the voice should say aloud (paraphrased). */
  speak(delegationId: null | string, content: string): void {
    for (const chunk of chunkForCommentary(content)) {
      this.send({
        content: chunk,
        delegation_id: delegationId,
        event_id: this.nextEventId('say'),
        type: 'session.commentary.append'
      })
    }
  }

  /** Steer the live persona mid-conversation (session-wide). */
  instruct(content: string): void {
    const text = content.trim().slice(0, APPEND_CHAR_LIMIT)

    if (text) {
      this.send({
        content: text,
        delegation_id: null,
        event_id: this.nextEventId('instr'),
        type: 'session.instructions.append'
      })
    }
  }

  /** The reply is already streamed through `speak()`, and GPT-Live's delegation needs no ack. */
  acceptDelegation(): void {
    // Intentionally empty: GPT-Live has no function-call response.
  }

  deliverResult(): void {
    // Intentionally empty: `speak()` streamed the reply as it was produced.
  }

  /** No explicit turn boundary in full duplex; a nudge tells the voice to answer now. */
  stopTurn(): void {
    this.instruct('The user has finished speaking. Respond now to what they said.')
  }

  /** Tap-to-resume: the remote track's autoplay may have been blocked (iOS). */
  resume(): void {
    // A second refusal leaves the audio paused; the tap target stays visible, so there is nothing more to do.
    void this.audio.play().catch(() => undefined)
  }

  setMuted(muted: boolean): void {
    for (const track of this.microphone?.getAudioTracks() ?? []) {
      track.enabled = !muted
    }

    this.send({
      event_id: this.nextEventId(muted ? 'mute' : 'unmute'),
      type: muted ? 'session.input_audio.mute' : 'session.input_audio.unmute'
    })
  }

  /** Graceful close: ask for `session.closed`, tear down after it (or a timeout). */
  close(): void {
    if (this.finalized) {
      return
    }

    if (!this.send({ type: 'session.close' })) {
      this.finish('close_requested', null)

      return
    }

    this.closeTimer = window.setTimeout(() => this.finish('close_requested', null), CLOSE_TIMEOUT_MS)
  }

  private finish(reason: string, usageSeconds: null | number): void {
    if (this.finalized) {
      return
    }

    this.finalized = true

    if (this.closeTimer) {
      window.clearTimeout(this.closeTimer)
      this.closeTimer = null
    }

    if (this.speakingProbe) {
      window.clearInterval(this.speakingProbe)
      this.speakingProbe = null
    }

    this.analyser?.disconnect()
    void this.audioContext?.close().catch(() => undefined)
    this.microphone?.getTracks().forEach(track => track.stop())
    this.events?.close()
    this.peer?.close()
    this.audio.srcObject = null
    this.audio.pause()
    this.handlers.onClosed(reason, usageSeconds)
  }
}
