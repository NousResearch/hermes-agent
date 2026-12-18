import {
  hermesApiAs,
  type OwnerScope,
  type ResolvedOwner,
  resolveOwnerNow
} from '@/api/client'
import { LiveCommentaryQueue } from '@/lib/voice-live-commentary'
import {
  engineKeyRoute,
  fetchVoiceLiveStatus,
  isLiveEngineMode,
  LIVE_AUTH_MODES,
  LIVE_ENGINE_MODES,
  LIVE_ENGINE_SIGN_IN,
  LIVE_ENGINE_VENDOR,
  type LiveAuthFallback,
  type LiveAuthMode,
  type LiveCredentialKind,
  type LiveEngineMode,
  type LiveEngineStatus,
  type LiveHistoryMessage,
  parseAuthFallback,
  parseVoiceLiveStatus,
  toLiveHistory,
  type VoiceChatMode,
  type VoiceLiveStatus
} from '@/lib/voice-live-meta'
import { LiveUtteranceHold } from '@/lib/voice-live-utterance-hold'
import { decodeServerEvent, encodeClientEvent, type LiveWireProtocol, parseWireProtocol } from '@/lib/voice-live-wire'
import { openTalkOverTap, TalkOverHold, type TalkOverTap } from '@/lib/voice-talk-over'

export {
  engineKeyRoute,
  fetchVoiceLiveStatus,
  isLiveEngineMode,
  LIVE_AUTH_MODES,
  LIVE_ENGINE_MODES,
  LIVE_ENGINE_SIGN_IN,
  LIVE_ENGINE_VENDOR,
  type LiveAuthFallback,
  type LiveAuthMode,
  type LiveCredentialKind,
  type LiveEngineMode,
  type LiveEngineStatus,
  type LiveHistoryMessage,
  parseAuthFallback,
  parseVoiceLiveStatus,
  toLiveHistory,
  type VoiceChatMode,
  type VoiceLiveStatus
}

/**
 * GPT-Live voice chat: the full-duplex voice frontend that DELEGATES to Hermes.
 *
 * `voice.voice_chat_mode: gpt-live` swaps the chained mic → STT → turn → TTS
 * loop for one OpenAI voice model (`gpt-live-1.1`) that listens and speaks at
 * the same time over WebRTC and has no tools of its own. Whenever the user
 * asks for real work it emits `session.delegation.created`; the desktop turns
 * that into an ordinary Hermes turn on the open session and streams the reply
 * back with `session.commentary.append`, which the voice says aloud.
 * Hermes keeps every capability — model choice, tools, memory, approvals.
 *
 * This module owns the transport only: session creation via the gateway
 * (the OpenAI key never reaches the renderer), the RTCPeerConnection, the
 * `oai-events` data channel, transcript accumulation and the command
 * surface the conversation hook drives. Vendor contract:
 * https://developers.openai.com/api/docs/guides/live-delegation
 */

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
  /** On the call's own clock (GPT-Live: its session timeline; others: wall time), so fragments
   *  of both speakers order by when they were said, not when their text arrived. */
  startMs: number
  endMs: number
  /** A user fragment's utterance (one per thing the user said; GPT-Live numbers them): whoever acts
   *  on an utterance (a delegation, a card answer, an aside) owns it, and nothing else may. */
  utterance?: number
  /** The vendor's conversation item the words belong to (one spoken reply, one transcribed user
   *  turn), when it names one. GPT-Live's transcript has no item ids. */
  item?: string
  /** The voice is reading out text Hermes handed it (`speak`, `wrapUp`): Hermes' answer, a card's
   *  question, already shown in the chat. Absent on the voice's own words. */
  relayed?: true
}

export interface VoiceLiveDelegationOptions {
  request?: string
  /** `aside`: the user spoke during the call and the voice opened no delegation for it (GPT-Live
   *  keeps a correction to the running task in its transcript); `request` is what they said. */
  action?: 'aside' | 'ask' | 'cancel' | 'steer'
  /** The utterance this acts on (`LiveTranscriptFragment.utterance`). */
  utterance?: number
}

export interface VoiceLiveTransport {
  readonly connected: boolean
  sessionId: null | string
  activeDelegationId: null | string
  start(history: LiveHistoryMessage[]): Promise<void>
  think(delegationId: null | string, content: string): void
  speak(delegationId: null | string, content: string): void
  /** Say one short "still working" line now, from the latest status note (null: none yet). */
  progress(delegationId: null | string, note: null | string): void
  /** The start of a long answer was spoken: close it in a sentence or two and point to the chat. */
  wrapUp(delegationId: null | string, fullAnswer: string, remainingItems: number): void
  instruct(content: string): void
  setMuted(muted: boolean): void
  close(): void
  /** The request was replaced: drop whatever of its reply is still waiting to be said. */
  dropQueuedSpeech?(): void
  /** The recent transcript window, newest last (re-read after a bare stop phrase settles). */
  contextWindow(): LiveTranscriptFragment[]
  /** Every word the user said is already in `contextWindow()` when a delegation arrives: the
   *  user's own words become the turn, and the voice's restated `request` reaches the model only.
   *  Absent: a delegation's `request`, when it has one, is the turn. */
  userWordsSettled?(): boolean
}

export interface VoiceLiveHandlers {
  /** Live voice model asked the backend (Hermes) for help. `context` is the recent
   *  transcript window, newest last — GPT-Live delegations carry no text, while
   *  Gemini Live passes the explicit request/action via `options`. */
  onDelegation: (delegationId: string, context: LiveTranscriptFragment[], options?: VoiceLiveDelegationOptions) => Promise<void> | void
  /** Vendor-side error. `fatal` when the session is gone. */
  onError: (message: string, fatal: boolean) => void
  /** `session.closed` arrived (or the transport dropped without it). */
  onClosed: (reason: string, usageSeconds: null | number) => void
  /** Transcript deltas, for captions / live UI. */
  onTranscript?: (fragment: LiveTranscriptFragment) => void
  /** The vendor's cumulative live hypothesis of the user's words before their transcript (Grok's
   *  `input_audio_transcription.updated`); display only, the next user `onTranscript` replaces it. */
  onUserHearing?: (text: string) => void
  /** The call's (echo-cancelled) microphone capture is open: the live UI's level meter reads it. */
  onMicStream?: (stream: MediaStream) => void
  /** The user cut the voice off: of item `item`'s words only `heard` were played (its transcript
   *  ran ahead of the audio). */
  onTranscriptCut?: (item: string, heard: string) => void
  /** Assistant audio output level hint: the remote track is speaking. */
  onSpeakingChange?: (speaking: boolean) => void
  /** The engine's VAD heard the user start / stop talking. GPT-Live has no such event: its input
   *  transcript deltas (`onTranscript`) stand in. */
  onUserSpeaking?: (speaking: boolean) => void
  /** Auto moved this call off the subscription (plan refused or allowance spent) onto the API key. */
  onAuthFallback?: (fallback: LiveAuthFallback) => void
}

const CLOSE_TIMEOUT_MS = 15_000
// Host candidates gather in a few ms (no STUN/TURN servers are configured) and the vendor
// answers with what it got, so never hold the call for a full gather.
export const ICE_GATHER_TIMEOUT_MS = 400
// Vendor cap: 500 tokens per append. ~4 chars/token, keep headroom.
const APPEND_CHAR_LIMIT = 1_400
// How much conversation the backend receives per delegation.
const CONTEXT_WINDOW_MS = 5 * 60_000
// Bound by characters, not fragments: transcript deltas are a few words each, so a fragment cap
// silently dropped everything but the last ~30-60s of a long spoken request. Matches the gateway's
// voice_context limit (which keeps the newest tail).
const CONTEXT_MAX_CHARS = 6_000

/** The recent conversation a delegation carries, oldest first, bounded by time and total
 *  characters (newest kept). Shared by every engine's transcript. */
export function transcriptWindow(transcript: LiveTranscriptFragment[]): LiveTranscriptFragment[] {
  const last = transcript.at(-1)

  if (!last) {
    return []
  }

  const floor = last.endMs - CONTEXT_WINDOW_MS
  const kept: LiveTranscriptFragment[] = []
  let chars = 0

  for (let i = transcript.length - 1; i >= 0; i--) {
    const fragment = transcript[i]

    if (fragment.endMs < floor || chars + fragment.text.length > CONTEXT_MAX_CHARS) {
      break
    }

    chars += fragment.text.length
    kept.push(fragment)
  }

  return kept.reverse()
}

/** What a model-voiced engine is told when the call connects (`voice.greeting`'s line as the model). */
export function greetingInstruction(greeting: string): string {
  return `The call just connected. Greet the user now with one short line in your own words, like "${greeting}", then listen.`
}

/** Tell a model-voiced engine to say one progress line while the task runs. */
export function progressInstruction(note: null | string): string {
  return (
    `The user's task is still running; it is not finished. Latest status: ${note ?? 'none yet'} ` +
    'Tell the user in one short first-person sentence what you are doing now, from that status only ' +
    '(such as "Still on it, checking prices on the last two now."). Never say any part is done, added ' +
    'or ready, do not guess the result and do not call a tool.'
  )
}

/** The closing line after the start of a long answer, said as is (or paraphrased by GPT-Live). */
export function wrapUpLine(remainingItems: number): string {
  const more = remainingItems > 0 ? `There ${remainingItems === 1 ? 'is one more item' : `are ${remainingItems} more items`}` : "There's more"

  return `${more}; the full answer is in the chat.`
}

/** What a model-voiced engine is told to close a long answer whose start it already said. */
export function wrapUpInstruction(fullAnswer: string, remainingItems: number): string {
  return (
    "You have just said the start of Hermes' answer; the whole answer is shown in the chat. In at most " +
    'two short sentences, without repeating what was said, tell the user what else it covers' +
    (remainingItems > 0 ? ` (${remainingItems} more items)` : '') +
    ' and that the full answer is in the chat. Keep every number exact. Do not call a tool. ' +
    `Full answer: ${fullAnswer.slice(0, APPEND_CHAR_LIMIT)}`
  )
}

function appendText(content: string): string {
  return content.replace(/\s+/g, ' ').trim().slice(0, APPEND_CHAR_LIMIT)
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
async function waitForIceGathering(connection: RTCPeerConnection): Promise<void> {
  if (connection.iceGatheringState === 'complete') {
    return
  }

  await new Promise<void>((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      connection.removeEventListener('icegatheringstatechange', onState)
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

export class VoiceLiveSession implements VoiceLiveTransport {
  readonly audio: HTMLAudioElement
  /** Whose (connection, profile) this session dials; null → the active scope.
   *  A Bot chat runs its GPT-Live session on the Bot's own profile, so the
   *  voice configured there is the voice that answers. */
  private readonly owner: null | OwnerScope
  private readonly handlers: VoiceLiveHandlers
  private peer: null | RTCPeerConnection = null
  private events: null | RTCDataChannel = null
  private microphone: null | MediaStream = null
  private closeTimer: null | number = null
  private finalized = false
  private started = false
  /** `voice.greeting` from the session response; said once on the first `session.started`. */
  private greeting = ''
  /** The call's data-channel dialect, named by the backend when it opened the call. */
  private wireProtocol: LiveWireProtocol = 'live'
  private eventCounter = 0
  private transcript: LiveTranscriptFragment[] = []
  private speakingProbe: null | number = null
  private analyser: null | AnalyserNode = null
  private audioContext: null | AudioContext = null
  private lastSpeaking = false
  private micMuted = false
  /** Reads the user talking over the voice off an uncancelled twin of the mic (voice-talk-over). */
  private talkOverTap: null | TalkOverTap = null
  /** The voice muted in place (locally: GPT-Live's own cut still truncates its reply) the moment
   *  the user talks over it. Their words transcribed confirm it; it lifts once the remote track
   *  goes quiet, after TALK_OVER_CONFIRM_MS with no words (a cough), or at the latest 3 s after
   *  words GPT-Live kept talking through (a backchannel). */
  private readonly talkOver = new TalkOverHold(silenced => {
    // Hung up: the voice stays silent whatever the hold says.
    this.audio.muted = silenced || this.hangingUp
  })
  /** The user hung up: terminal for media. Set before any release starts; every unmute path and
   *  every late capture checks it. */
  private hangingUp = false
  /** The newest task note, held until the user next speaks (see `think`). */
  private heldNote: null | { delegationId: null | string; text: string } = null
  /** Utterance tracking and the delegation hold (`voice-live-utterance-hold.ts`). */
  private readonly utterances: LiveUtteranceHold
  /** What the voice says now is text it was handed to read (`speak`): from that hand-off until the
   *  user next speaks or the voice is asked for words of its own (`progress`). */
  private relaying = false
  /** Where on the call's clock the latest hand-off was made: user words that started before it
   *  were said before the voice began reading (their transcript lands late), so they end nothing. */
  private relayFromMs = 0
  /** How far the call's clock runs behind wall time, from the least-delayed event seen so far. */
  private clockLagMs: null | number = null
  /** Results wait here while the voice is still voicing the previous one (voice-live-commentary.ts). */
  private readonly commentary = new LiveCommentaryQueue(
    (delegationId, content) => {
      this.relaying = true
      this.relayFromMs = this.callClockNow()
      this.appendCommentary(delegationId, content)
    },
    () => this.utterances.pending
  )
  sessionId: null | string = null
  /** A call on Nous credits: the gateway session the backend ends at hang-up (`release_id` in the
   *  session answer; `handleStarted` replaces `sessionId` with the vendor's own id). Cleared once
   *  the release is asked for, so it is asked for once. */
  private releaseId: null | string = null
  /** Where the session was created (connection + profile, resolved once), so the release reaches
   *  that backend profile even if the app switched gateways or profiles before the call tore down. */
  private releaseOwner: null | ResolvedOwner = null
  /** The delegation currently being answered by Hermes; late results for an
   *  older id are dropped by the conversation hook. */
  activeDelegationId: null | string = null

  constructor(handlers: VoiceLiveHandlers, owner: null | OwnerScope = null) {
    this.handlers = handlers
    this.owner = owner
    this.utterances = new LiveUtteranceHold({
      activeDelegationId: () => this.activeDelegationId,
      asideExpired: () => this.commentary.clear(),
      contextWindow: () => this.contextWindow(),
      delegationRecovered: id => this.delegationOpened(id),
      finalized: () => this.finalized,
      onDelegation: (id, context, options) => handlers.onDelegation(id, context, options)
    })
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

    for (const frame of encodeClientEvent(this.wireProtocol, event)) {
      this.events.send(JSON.stringify(frame))
    }

    return true
  }

  /** Recent conversation, oldest first (see `transcriptWindow`). */
  contextWindow(): LiveTranscriptFragment[] {
    return transcriptWindow(this.transcript)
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

    const connection = new RTCPeerConnection()
    this.peer = connection

    connection.addEventListener('track', event => {
      if (this.hangingUp) {
        return
      }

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

    const microphone = await navigator.mediaDevices.getUserMedia({
      audio: { autoGainControl: true, echoCancellation: true, noiseSuppression: true }
    })

    // A hangup during any await below already ran finish(): stop what arrived late, go no further.
    if (this.finalized || this.hangingUp) {
      microphone.getTracks().forEach(track => track.stop())

      return
    }

    this.microphone = microphone
    this.handlers.onMicStream?.(microphone)
    const tapIO = {
      muted: () => this.micMuted,
      onTalkOver: () => {
        if (!this.hangingUp && !this.finalized) {
          this.talkOver.heard()
        }
      },
      // The probe's speaking read (sound within the last ~0.4 s): one 10 ms analyser window every
      // 100 ms misses quiet syllables, and talk-over needs the voice audible on consecutive frames.
      voiceAudible: () => this.lastSpeaking && !this.talkOver.silenced
    }
    void openTalkOverTap(microphone, tapIO).then(tap => {
      if (this.finalized || this.hangingUp) {
        tap?.close()
      } else {
        this.talkOverTap = tap
      }
    })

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

    if (this.finalized) {
      return
    }

    const sdp = connection.localDescription?.sdp

    if (!sdp) {
      throw new Error('Missing local SDP offer')
    }

    // Resolved once, ambient connection included: the create and the release must reach the same
    // backend profile even when the user switches gateways mid-call.
    const requestOwner = resolveOwnerNow(this.owner ?? undefined)

    const response = await hermesApiAs<{
      auth_fallback?: unknown
      greeting?: string
      ok: boolean
      protocol?: string
      release_id?: string
      session?: { id: string }
      transport?: { sdp: string; type: string }
    }>(requestOwner, {
      body: { engine: 'gpt-live', history, sdp },
      method: 'POST',
      path: '/api/audio/voice-live/session',
      // Above the backend's whole-start budget (speech/voice/live_auth.py STARTUP_BUDGET_S, 40 s,
      // fallbacks included), so a session it opens is never answered after this wait gave up.
      timeoutMs: 45_000
    })

    // A session the backend opened on Nous credits is billed until it is released, also when
    // the hangup landed during the request.
    this.releaseId = typeof response?.release_id === 'string' && response.release_id ? response.release_id : null
    this.releaseOwner = requestOwner

    if (this.finalized) {
      this.release()

      return
    }

    if (!response?.ok || !response.transport?.sdp) {
      throw new Error('GPT-Live session creation failed')
    }

    this.sessionId = response.session?.id ?? null
    this.wireProtocol = parseWireProtocol(response.protocol)
    this.greeting = response.greeting?.trim() ?? ''
    const fallback = parseAuthFallback(response.auth_fallback)

    if (fallback) {
      this.handlers.onAuthFallback?.(fallback)
    }
    await connection.setRemoteDescription({ sdp: response.transport.sdp, type: 'answer' })
  }

  /** The call is connected: say the configured greeting once, then record the session. */
  private handleStarted(sessionId: string | undefined): void {
    if (!this.started && this.greeting) {
      this.appendCommentary(null, this.greeting)
    }

    this.started = true
    this.sessionId = sessionId ?? this.sessionId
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

        if (loud) {
          this.commentary.voiceHeard()
        }
        const speaking = loud || quietFrames < 4

        if (speaking !== this.lastSpeaking) {
          this.lastSpeaking = speaking
          this.handlers.onSpeakingChange?.(speaking)
        }

        // The reply the user talked over was cut (or ended): what comes next is heard.
        if (!speaking) {
          this.talkOver.release()
        }
      }, 100)
    } catch {
      // No analyser → no speaking indicator; the conversation still works.
    }
  }

  private handleEvent(raw: string): void {
    let event: LiveServerEvent

    try {
      event = decodeServerEvent(JSON.parse(raw) as Record<string, unknown>) as unknown as LiveServerEvent
    } catch {
      return
    }

    // Hung up: only the server's close still matters. A transcript or error the channel delivers
    // while the call winds down belongs to a call the user already left.
    if (this.hangingUp && event.type !== 'session.closed') {
      return
    }

    switch (event.type) {
      case 'session.started':
        this.handleStarted(event.session?.id)

        return

      case 'session.input_transcript.delta':
      case 'session.output_transcript.delta':
        this.handleTranscript(event)

        return

      case 'session.delegation.created': {
        const id = event.delegation?.id

        if (id && !this.utterances.joinsRecovery(id)) {
          this.delegationOpened(id)
          this.utterances.delegationCreated(id)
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

  private delegationOpened(id: string): void {
    this.activeDelegationId = id
    this.commentary.keepOnly(id)
  }

  private handleTranscript(event: LiveServerEvent): void {
    const fragment = this.transcriptFragment(event)

    // The user's transcript trails their audio; the voice's can run ahead of its playback.
    if (fragment.speaker === 'user') {
      this.noteCallClock(event.end_ms)
    }

    this.transcript.push(fragment)

    if (this.transcript.length > 2_000) {
      this.transcript.splice(0, this.transcript.length - 1_500)
    }

    const said = fragment.text.trim() !== ''

    if (fragment.speaker === 'user' && said && fragment.startMs >= this.relayFromMs) {
      this.relaying = false
    }

    if (fragment.speaker === 'user' && said) {
      this.talkOver.confirm()
    }

    if (fragment.speaker === 'assistant' && said) {
      this.commentary.voiceHeard()
    }

    this.handlers.onTranscript?.(fragment)

    if (fragment.speaker === 'user') {
      this.deliverHeldNote()
      this.utterances.heardUser(fragment.text)
    } else if (said && !fragment.relayed) {
      this.utterances.heardVoice(fragment.text)
    }
  }

  /** Quiet task state for the live model ("Hermes is running the tests…"). Held, not sent: live,
   *  GPT-Live answers every thinking append it gets while idle with an unprompted line, although
   *  the vendor documents it as "not spoken on append" and offers no flag to suppress a reply. The
   *  newest note goes out when the user starts talking, the one moment it may be asked for. */
  think(delegationId: null | string, content: string): void {
    const text = appendText(content)

    if (text) {
      this.heldNote = { delegationId, text }
    }
  }

  private transcriptFragment(event: LiveServerEvent): LiveTranscriptFragment {
    const user = event.type === 'session.input_transcript.delta'

    return {
      endMs: event.end_ms ?? 0,
      speaker: user ? 'user' : 'assistant',
      startMs: event.start_ms ?? 0,
      text: event.delta ?? '',
      ...(user ? { utterance: this.utterances.openUtterance() } : this.relaying ? { relayed: true as const } : {})
    }
  }

  /** GPT-Live has no speech-started event: the first input transcript delta is the earliest sign. */
  private deliverHeldNote(): void {
    const note = this.heldNote

    if (note) {
      this.heldNote = null
      this.appendThinking(note.delegationId, note.text)
    }
  }

  private appendThinking(delegationId: null | string, text: string): void {
    this.send({
      content: text,
      delegation_id: this.utterances.wireId(delegationId),
      event_id: this.nextEventId('think'),
      type: 'session.thinking.append'
    })
  }

  /** A result the voice should say aloud (GPT-Live is trained to paraphrase it; the persona's
   *  result policy asks for it as given): what it says next is that result. */
  speak(delegationId: null | string, content: string): void {
    this.commentary.say(delegationId, content)
  }

  dropQueuedSpeech(): void {
    this.utterances.releaseAsides()
    this.commentary.clear()
  }

  private noteCallClock(endMs: number | undefined): void {
    if (endMs) {
      const lag = Date.now() - endMs
      this.clockLagMs = this.clockLagMs === null ? lag : Math.min(this.clockLagMs, lag)
    }
  }

  /** Now on the call's clock (0 before any timed event: every user word then counts as new). */
  private callClockNow(): number {
    return this.clockLagMs === null ? 0 : Date.now() - this.clockLagMs
  }

  private appendCommentary(delegationId: null | string, content: string): void {
    for (const chunk of chunkForCommentary(content)) {
      this.send({
        content: chunk,
        delegation_id: this.utterances.wireId(delegationId),
        event_id: this.nextEventId('say'),
        type: 'session.commentary.append'
      })
    }
  }

  /** A spoken progress line in the voice's own words. Never commentary: GPT-Live paraphrases
   *  commentary aloud, so the note inside it was read out word for word. A thinking append that
   *  asks for one line is the vendor's documented way to get a reply without dictating it. */
  progress(delegationId: null | string, note: null | string): void {
    this.relaying = false
    this.appendThinking(delegationId, appendText(progressInstruction(note)))
  }

  wrapUp(delegationId: null | string, _fullAnswer: string, remainingItems: number): void {
    this.speak(delegationId, wrapUpLine(remainingItems))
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

  setMuted(muted: boolean): void {
    this.micMuted = muted

    for (const track of this.microphone?.getAudioTracks() ?? []) {
      track.enabled = !muted
    }

    this.send({
      event_id: this.nextEventId(muted ? 'mute' : 'unmute'),
      type: muted ? 'session.input_audio.mute' : 'session.input_audio.unmute'
    })
  }

  /** Hang up: the user's media stops now (mic, both captures, the talk-over detector, the voice),
   *  `session.close` goes out on the data channel at once, and the call tears down on
   *  `session.closed` (or a timeout). On Nous credits the gateway close runs beside it, never
   *  gating it. */
  close(): void {
    if (this.finalized || this.hangingUp) {
      return
    }

    this.commentary.dispose()
    // Nothing is handed to Hermes from a call that is hanging up (a recovery due inside the close).
    this.utterances.dispose()
    this.stopMedia()
    this.release()
    this.closeOverDataChannel()
  }

  /** Terminal for what the user hears and what the call hears; safe to repeat. */
  private stopMedia(): void {
    this.hangingUp = true
    this.microphone?.getTracks().forEach(track => track.stop())
    this.talkOverTap?.close()
    this.talkOverTap = null
    this.talkOver.release()

    if (this.speakingProbe) {
      window.clearInterval(this.speakingProbe)
      this.speakingProbe = null
    }

    this.analyser?.disconnect()
    this.audio.muted = true
    this.audio.pause()
  }

  private closeOverDataChannel(): void {
    if (this.finalized) {
      return
    }

    if (!this.send({ type: 'session.close' })) {
      this.finish('close_requested', null)

      return
    }

    this.closeTimer = window.setTimeout(() => this.finish('close_requested', null), CLOSE_TIMEOUT_MS)
  }

  /** End a Nous-credits session on the gateway through the backend (which holds the credential
   *  that opened it): once, best effort. A missed close is billed at most until the gateway's
   *  5-minute sweep, so nothing retries it or waits on it. */
  private release(): void {
    const releaseId = this.releaseId

    if (!releaseId) {
      return
    }

    this.releaseId = null
    void hermesApiAs(this.releaseOwner ?? resolveOwnerNow(), {
      body: { engine: 'gpt-live', release_id: releaseId },
      method: 'POST',
      path: '/api/audio/voice-live/release',
      timeoutMs: 25_000
    }).catch(() => undefined)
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

    this.utterances.dispose()
    this.commentary.dispose()
    this.stopMedia()
    void this.audioContext?.close().catch(() => undefined)
    this.events?.close()
    this.peer?.close()
    this.audio.srcObject = null
    // A call that dropped on Nous credits is still released.
    this.release()
    this.handlers.onClosed(reason, usageSeconds)
  }
}
