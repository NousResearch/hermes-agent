/**
 * The captions a live voice call adds to the chat (store/voice-spoken-lines.ts): the voice's own
 * words, never Hermes' answer it is handed to read, and the user's words it answered itself.
 *
 * - Each line is bound to the chat on screen when it starts (`begin`), and filed when it ends.
 * - Hermes' answer: from the first hand-off (`handOff`) until the user speaks again, the voice is
 *   reading text the chat already shows. A hand-off closes the voice's line in progress (its "On
 *   it."), later hand-offs of the same answer do not (each would cut the reading into words), and
 *   a line read then is dropped when it mostly repeats what was handed over (`echoesShownText`).
 * - Small talk: what the user says waits, with the voice's replies to it, until the voice has
 *   replied (plus `REPLY_GRACE_MS`, the time a delegation takes to arrive behind its "On it.") or,
 *   with no reply, `UNANSWERED_HOLD_MS` after the user stopped. Words a Hermes turn took meanwhile
 *   (`delegated`: a request said in two breaths is one prompt row) are dropped; the rest become
 *   "You said" lines, each before the voice's reply to it, which is shown even when it restates
 *   the answer ("That's done: the tests pass."), since it answers a new question.
 */
import {
  createLiveSpokenLineBuffer,
  echoesShownText,
  type LiveSpokenLineBuffer,
  type VoiceSpokenLineSink
} from '@/store/voice-spoken-lines'

interface LiveVoiceCaptionsOptions {
  /** Where a line starting now will be shown (the chat on screen), or null. */
  begin: () => null | VoiceSpokenLineSink
  /** The voice is still producing audio. */
  isSpeaking: () => boolean
  /** Text the chat already shows that the voice may read out (Hermes' answer, a card's question). */
  shown: () => readonly string[]
}

interface QueuedLine {
  /** The user's words, the voice's reply to them, or another line of the voice's own. */
  kind: 'heard' | 'reply' | 'said'
  show: null | VoiceSpokenLineSink
  text: string
}

interface SaidContext {
  /** The line answers user words still waiting in the queue. */
  answersUser: boolean
  /** `delegated` calls when it began: a request taken mid-line makes it an acknowledgement. */
  delegations: number
  show: null | VoiceSpokenLineSink
}

/** After the voice replied to the user's words: time for a delegation to land behind its reply. */
const REPLY_GRACE_MS = 1_500
/** The user's words with no reply yet: how long after they stopped they wait for one. */
const UNANSWERED_HOLD_MS = 15_000

export class LiveVoiceCaptions {
  private delegations = 0
  private readonly heard: LiveSpokenLineBuffer
  private queue: QueuedLine[] = []
  private releaseTimer: null | ReturnType<typeof setTimeout> = null
  private relaying = false
  private readonly said: LiveSpokenLineBuffer

  constructor(private readonly options: LiveVoiceCaptionsOptions) {
    this.heard = createLiveSpokenLineBuffer({
      begin: options.begin,
      isSpeaking: () => false,
      onLine: (text, show) => {
        this.queue.push({ kind: 'heard', show, text })
        this.holdQueue(UNANSWERED_HOLD_MS)
      }
    })
    this.said = createLiveSpokenLineBuffer<SaidContext>({
      begin: () => {
        this.heard.flush()

        return {
          answersUser: !this.relaying && this.waitingForUser(),
          delegations: this.delegations,
          show: options.begin()
        }
      },
      isSpeaking: options.isSpeaking,
      onLine: (text, { answersUser, delegations, show }) => {
        const reply = answersUser && delegations === this.delegations

        this.queue.push({ kind: reply ? 'reply' : 'said', show, text })

        if (!this.waitingForUser()) {
          this.release()
        } else if (reply) {
          this.holdQueue(REPLY_GRACE_MS)
        }
      }
    })
  }

  /** A transcript delta of the user. */
  userSaid(delta: string): void {
    if (!delta.trim()) {
      return
    }

    this.said.flush()
    this.relaying = false
    this.heard.push(delta)
    this.holdQueue(UNANSWERED_HOLD_MS)
  }

  /** A transcript delta of the voice. */
  voiceSaid(delta: string): void {
    this.said.push(delta)
  }

  /** The voice is handed text the chat shows, to read out. */
  handOff(): void {
    if (!this.relaying) {
      this.said.flush()
      this.relaying = true
    }
  }

  /** A Hermes turn took what the user just said: it has its own prompt row. */
  delegated(): void {
    this.delegations += 1
    this.heard.flush()
    this.queue = this.queue.flatMap(line =>
      line.kind === 'heard' ? [] : [{ ...line, kind: line.kind === 'reply' ? ('said' as const) : line.kind }]
    )
    this.release()
  }

  /** The call ended: file what is in progress. */
  flush(): void {
    this.said.flush()
    this.heard.flush()
    this.release()
  }

  dispose(): void {
    this.said.dispose()
    this.heard.dispose()
    this.clearReleaseTimer()
    this.queue = []
  }

  private waitingForUser(): boolean {
    return this.queue.some(line => line.kind === 'heard')
  }

  private holdQueue(ms: number) {
    this.clearReleaseTimer()
    this.releaseTimer = setTimeout(() => this.release(), ms)
  }

  /** File every queued line in order: the user's words as "You said", the voice's lines after. */
  private release() {
    const lines = this.queue
    this.queue = []
    this.clearReleaseTimer()

    for (const { kind, show, text } of lines) {
      if (kind === 'heard') {
        show?.(text, 'user')
      } else if (kind === 'reply' || !echoesShownText(text, this.options.shown())) {
        show?.(text)
      }
    }
  }

  private clearReleaseTimer() {
    if (this.releaseTimer !== null) {
      clearTimeout(this.releaseTimer)
      this.releaseTimer = null
    }
  }
}
