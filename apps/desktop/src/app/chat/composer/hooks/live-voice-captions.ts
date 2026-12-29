/**
 * The captions a live voice call adds to the chat (store/voice-spoken-lines.ts): the voice's own
 * words, never what it was handed to read, and the user's words it answered itself.
 *
 * - One row per thing said: a voice line runs until the voice goes quiet (or the vendor starts a
 *   new reply item), a user line is one utterance (the transport's number, else its item). The
 *   other speaker talking meanwhile cuts neither (the call is full duplex).
 * - Who is speaking for whom decides, never the wording: a line the transport marks `relayed`
 *   (Hermes' answer, a card's question, a long answer's close: all in the chat already) is never
 *   filed, however the voice rephrased it. Handed something mid-sentence, the voice finishes its
 *   own sentence first.
 * - A backchannel ("Uh-huh", "Sounds great!" while the user is still talking) is not a line: a
 *   voice line that began inside an utterance the user then went on talking in is dropped; if it is
 *   a short finished exclamation ("Mm-hm.") only that is, and what the voice says next ("I'll
 *   compare the forecasts.") is its own line. A short reply to words the user had finished stays.
 * - A reply the user cut off keeps only the words they heard (`voiceCut`).
 * - Each line is bound to the chat on screen, and to where that chat stood, when it starts
 *   (`begin`), and filed once over and the voice is quiet (a cut can still trim it), never ahead of
 *   a line said before it that is still open.
 * - Small talk: what the user says waits, with the voice's replies to it, until the voice has
 *   replied (plus `REPLY_GRACE_MS`, the time a delegation takes to arrive behind its "On it.") or,
 *   with no reply, `UNANSWERED_HOLD_MS` after the user stopped. Words a Hermes turn took meanwhile
 *   (`delegated`: a request said in two breaths is one prompt row) are dropped; the rest become
 *   "You said" lines, each before the voice's reply to it (`filedHeard`: a question the voice
 *   answered there is never repeated in a later request).
 */
import type { LiveTranscriptFragment } from '@/lib/voice-live'
import type { VoiceSpokenLineSink } from '@/store/voice-spoken-lines'

interface LiveVoiceCaptionsOptions {
  /** Where a line starting now will be shown (the chat on screen), or null. */
  begin: () => null | VoiceSpokenLineSink
  /** The voice is still producing audio. */
  isSpeaking: () => boolean
  /** The user's words up to `endMs` (call clock) were filed as "You said": no hand-off took them. */
  filedHeard?: (endMs: number) => void
  /** What the user said that is not in the chat yet (display only, '' once it is): their words of
   *  every utterance not yet filed as "You said" nor taken by a hand-off, then the vendor's live
   *  hypothesis of the one still being spoken. */
  onInterim?: (text: string) => void
}

interface Line {
  /** The user's words, or the voice's. */
  kind: 'heard' | 'said'
  /** A voice line that began inside a user utterance the user then went on talking in. */
  backchannel?: boolean
  /** The vendor item (voice) or the utterance (user) the line is. */
  key?: number | string
  /** The user utterance still open when a voice line began. */
  overlaps?: number | string
  /** The voice is reading what it was handed: never filed. */
  relayed: boolean
  show: null | VoiceSpokenLineSink
  /** When the line began, and its latest words ended, on the call's clock (`LiveTranscriptFragment`). */
  startMs: number
  endMs: number
  text: string
}

type TimerName = 'heardTimer' | 'releaseTimer' | 'saidTimer'

/** After the voice replied to the user's words: time for a delegation to land behind its reply. */
const REPLY_GRACE_MS = 1_500
/** The user's words with no reply yet: how long after they stopped they wait for one. */
const UNANSWERED_HOLD_MS = 15_000
/** Quiet after the voice's last words (with no audio playing) before its line is over. */
const SAID_SETTLE_MS = 1_200
/** Quiet after the user's last words before their utterance is over (GPT-Live closes one at 1.5 s). */
const HEARD_SETTLE_MS = 1_600
/** A finished exclamation of at most this many words before the user talks on is an interjection. */
const BACKCHANNEL_WORDS = 3
/** A pause in the voice's speech longer than this after a reading ends it: what follows is its own. */
const RELAY_GAP_MS = 500

const WORD_RE = /[\p{L}\p{N}]/u
const SENTENCE_END_RE = /[.!?。！？]["'”’)\]]*(?:\s|$)/u
const ENDS_SENTENCE_RE = /[.!?。！？]["'”’)\]]*\s*$/u

/** A short finished exclamation ("Mm-hm.", "Sounds great!"), not the start of a sentence. */
function isInterjection(text: string): boolean {
  return ENDS_SENTENCE_RE.test(text) && text.trim().split(/\s+/).length <= BACKCHANNEL_WORDS
}

/** Where `text`'s first sentence ends (the index after it), or -1. */
function sentenceEnd(text: string): number {
  const match = SENTENCE_END_RE.exec(text)

  return match ? match.index + match[0].length : -1
}

export class LiveVoiceCaptions {
  private heard: Line | null = null
  private heardTimer: null | ReturnType<typeof setTimeout> = null
  private queue: Line[] = []
  private releaseTimer: null | ReturnType<typeof setTimeout> = null
  private said: Line | null = null
  private saidTimer: null | ReturnType<typeof setTimeout> = null
  /** Utterances counted here, for a transport that numbers none. */
  private utterances = 0
  /** The vendor's running hypothesis of words not transcribed yet (`userHearing`). */
  private hearing = ''
  private shownInterim = ''

  constructor(private readonly options: LiveVoiceCaptionsOptions) {}

  /** A transcript fragment of the user. */
  userSaid(fragment: LiveTranscriptFragment): void {
    if (!fragment.text.trim()) {
      return
    }

    const key = fragment.utterance ?? fragment.item ?? this.heard?.key ?? ++this.utterances

    if (this.heard && this.heard.key !== key) {
      this.closeHeard()
    }

    // The user went on talking over what the voice began saying inside this utterance.
    if (WORD_RE.test(fragment.text)) {
      const said = this.said

      if (said?.overlaps === key && !said.relayed && fragment.startMs > said.startMs && isInterjection(said.text)) {
        this.clearTimer('saidTimer')
        this.said = null
      }

      for (const line of [this.said, ...this.queue]) {
        if (line?.kind === 'said' && line.overlaps === key && fragment.startMs > line.startMs) {
          line.backchannel = true
        }
      }
    }

    this.heard ??= {
      endMs: fragment.endMs,
      key,
      kind: 'heard',
      relayed: false,
      show: this.options.begin(),
      startMs: fragment.startMs,
      text: ''
    }
    this.heard.text += fragment.text
    this.heard.endMs = fragment.endMs
    this.hearing = ''
    this.restart('heardTimer', () => this.closeHeard(), HEARD_SETTLE_MS)
    this.clearTimer('releaseTimer')
    this.publishInterim()
  }

  /** The vendor's cumulative live hypothesis of what the user is saying, before its transcript
   *  (Grok's `input_audio_transcription.updated`). Display only: the next `userSaid` replaces it. */
  userHearing(text: string): void {
    this.hearing = text
    this.publishInterim()
  }

  /** A transcript fragment of the voice. */
  voiceSaid(fragment: LiveTranscriptFragment): void {
    let { text } = fragment
    const relayed = Boolean(fragment.relayed)

    if (!text) {
      return
    }

    const newItem = this.said?.key !== undefined && fragment.item && fragment.item !== this.said.key
    // After a pause, the voice's own words end a reading (it answers a question asked over it).
    const readingOver = this.said?.relayed && !relayed && fragment.startMs - this.said.endMs > RELAY_GAP_MS

    if (newItem || readingOver) {
      this.closeSaid()
    }

    // Handed something to read while saying its own words: it finishes its own sentence first.
    if (this.said && relayed && !this.said.relayed) {
      const end = ENDS_SENTENCE_RE.test(this.said.text) ? 0 : sentenceEnd(text)

      if (end < 0) {
        this.appendSaid(text)

        return
      }

      this.appendSaid(text.slice(0, end))
      text = text.slice(end)
      this.closeSaid()
    }

    this.said ??= {
      endMs: fragment.endMs,
      key: fragment.item,
      kind: 'said',
      ...(this.heard ? { overlaps: this.heard.key } : {}),
      relayed,
      show: this.options.begin(),
      startMs: fragment.startMs,
      text: ''
    }
    this.appendSaid(text)
    this.said.endMs = fragment.endMs
  }

  /** The user cut the voice off: of item `item`'s words, only `heard` were played. */
  voiceCut(item: string, heard: string): void {
    for (const line of [this.said, ...this.queue]) {
      if (line?.kind === 'said' && line.key === item) {
        line.text = heard
      }
    }
  }

  /** A Hermes turn took what the user just said: it has its own prompt row. */
  delegated(): void {
    this.heard = null
    this.hearing = ''
    this.clearTimer('heardTimer')
    this.queue = this.queue.filter(line => line.kind !== 'heard')
    this.release()
    this.publishInterim()
  }

  /** The call ended: file what is in progress. The live words go blank with it, so the next call's
   *  first words show even when they repeat this call's last hypothesis. */
  flush(): void {
    this.closeSaid()
    this.closeHeard()
    this.release(true)
    this.hearing = ''
    this.publishInterim()
  }

  dispose(): void {
    this.clearTimer('heardTimer')
    this.clearTimer('saidTimer')
    this.clearTimer('releaseTimer')
    this.heard = null
    this.said = null
    this.queue = []
    this.hearing = ''
    this.publishInterim()
  }

  private publishInterim() {
    const unfiled = this.queue.filter(line => line.kind === 'heard').map(line => line.text)
    const text = [...unfiled, this.heard?.text ?? '', this.hearing].join(' ').replace(/\s+/g, ' ').trim()

    if (text !== this.shownInterim) {
      this.shownInterim = text
      this.options.onInterim?.(text)
    }
  }

  private appendSaid(text: string) {
    this.said!.text += text
    this.restart('saidTimer', () => this.settleSaid(), SAID_SETTLE_MS)
  }

  private settleSaid() {
    if (this.options.isSpeaking()) {
      this.restart('saidTimer', () => this.settleSaid(), SAID_SETTLE_MS)
    } else {
      this.closeSaid()
    }
  }

  private closeSaid() {
    this.clearTimer('saidTimer')
    const line = this.said
    this.said = null

    if (line) {
      this.queue.push(line)
      this.settleQueue()
    }
  }

  private closeHeard() {
    this.clearTimer('heardTimer')
    const line = this.heard
    this.heard = null

    if (line) {
      this.queue.push(line)
      this.settleQueue()
    }
  }

  /** Release now, or hold while the user's words wait for the voice's reply (or a delegation). */
  private settleQueue() {
    const heard = this.queue.filter(line => line.kind === 'heard')

    if (this.heard) {
      return
    }

    if (!heard.length) {
      this.release()

      return
    }

    const replied = this.queue.some(line => line.kind === 'said' && heard.some(words => words.startMs <= line.startMs))
    this.restart('releaseTimer', () => this.release(), replied ? REPLY_GRACE_MS : UNANSWERED_HOLD_MS)
  }

  /** File the queued lines in the order they were said (the user's words as "You said"): once the
   *  voice is quiet, and only those said before a voice line still open. */
  private release(now = false) {
    if (this.heard) {
      return
    }

    if (!now && this.options.isSpeaking()) {
      this.restart('releaseTimer', () => this.release(), SAID_SETTLE_MS)

      return
    }

    const open = this.said?.startMs ?? Infinity
    const sorted = this.queue.sort((a, b) => a.startMs - b.startMs)
    const lines = sorted.filter(line => line.startMs < open)
    this.queue = sorted.filter(line => line.startMs >= open)
    this.clearTimer('releaseTimer')

    // Filed (or dropped) words leave the live line in the same tick their caption lands.
    this.publishInterim()

    for (const { backchannel, endMs, kind, relayed, show, text } of lines) {
      const clean = text.replace(/\s+/g, ' ').trim()

      if (relayed || backchannel || !WORD_RE.test(clean)) {
        continue
      }

      if (kind === 'heard') {
        show?.(clean, 'user')
        this.options.filedHeard?.(endMs)
      } else {
        show?.(clean)
      }
    }
  }

  private restart(name: TimerName, run: () => void, ms: number) {
    this.clearTimer(name)
    this[name] = setTimeout(() => {
      this[name] = null
      run()
    }, ms)
  }

  private clearTimer(name: TimerName) {
    const timer = this[name]

    if (timer !== null) {
      clearTimeout(timer)
      this[name] = null
    }
  }
}
