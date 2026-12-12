import type { LiveTranscriptFragment } from '@/lib/voice-live'
import { isVoiceStatusQuestion, isVoiceStopCommand } from '@/lib/voice-stop-word'

/**
 * What a live voice call does with the user's corrections to the task Hermes is on: which answer a
 * steer leaves to be voiced (so the abandoned answer is never read out), and whether words the
 * voice did not hand off concern the task. State, rules and timers only; the conversation hook
 * (use-voice-live-conversation.ts) wires them to React and the transport.
 */

export interface PendingVoiceResponse {
  /** The reply's bubbles in order (`text` is them joined on a blank line). `correction`: how many
   *  spoken correction rows (a steer's, an aside's: `display_metadata.voice_aside`) come before it. */
  bubbles: readonly { correction: number; id: string; startedAt?: number; text: string }[]
  /** How many such rows the reply's window holds. */
  corrections: number
  id: string
  pending: boolean
  text: string
}

/** "Okay." / "Thanks!" said over a result is a reaction, not a change to the task. */
const ASIDE_MIN_WORDS = 3
/** GPT-Live stops talking when the user breaks in, before their words transcribe: an utterance
 *  starting this soon after the voice went quiet on a result broke into it. */
const OVER_RESULT_GRACE_MS = 1_500
/** How long the voice's own reply to words it did not hand off is awaited before judging them. */
const ASIDE_REPLY_WAIT_MS = 4_000
const ASIDE_REPLY_QUIET_MS = 700
const ASIDE_REPLY_POLL_MS = 200
/** The voice answered with a promise of work it cannot do itself (it has no tools): "Sure, I'll
 *  compare Lisbon, Madrid and Rome", "Okay, checking Rome". Live, GPT-Live says exactly this both
 *  when it hands the change off and when it forgets to. */
const PROMISED_WORK = /\b(i'll|i will|let me|checking|comparing)\b/i

/** What the voice said after the user's last words in `context`. */
function voiceReplyAfterUser(context: readonly LiveTranscriptFragment[]): string {
  const lastUser = context.findLastIndex(fragment => fragment.speaker === 'user')

  return context
    .slice(lastUser + 1)
    .map(fragment => fragment.text)
    .join('')
    .trim()
}

/** What answers the user's last spoken correction: the bubbles after its row. A steer adds that row
 *  to the transcript as it is sent (the optimistic correction, later the stored row, both flagged
 *  `voice_aside`), so the answer it redirected (that bubble, whatever words it still gains, and
 *  everything above it) is never voiced, and the redirected answer is, whenever it shows: before or
 *  after the gateway acknowledges the steer. Null when nothing follows the row yet. */
export function afterLastCorrection(response: null | PendingVoiceResponse): null | PendingVoiceResponse {
  if (!response || response.bubbles.every(bubble => bubble.correction === response.corrections)) {
    return response
  }

  const bubbles = response.bubbles.filter(bubble => bubble.correction === response.corrections)
  const first = bubbles[0]

  return first ? { ...response, bubbles, id: first.id, text: bubbles.map(bubble => bubble.text).join('\n\n') } : null
}

/** The call as an aside is judged against it (read live: the wait spans other events). */
export interface AsideView {
  contextWindow: () => readonly LiveTranscriptFragment[]
  /** Bumped by every delegation the call opens or cancels. */
  generation: () => number
  live: () => boolean
  quietFor: (now: number) => number
  speaking: () => boolean
  /** Hermes is on the task, or its result has not been said yet. */
  taskOpen: () => boolean
}

/** Where the running turn stands for `LiveVoiceCorrections.speakable`. */
export interface SpeakableTurn {
  /** The turn has stayed over long enough to count as finished. */
  settled: boolean
  /** Hermes steps (tool results) the turn has taken; absent when unknown. */
  steps?: number
}

const overtakenTurn = (response: PendingVoiceResponse) => ({
  at: Date.now() / 1000,
  ids: new Set(response.bubbles.map(bubble => bubble.id))
})

export class LiveVoiceCorrections {
  /** Hermes' result was handed to the voice and it has not finished saying it yet. */
  private resultAiring = false
  /** Hermes' step count when an aside joined the running turn, until the turn shows whether it
   *  read the aside (see `overtakenByAside`). */
  private asideAtStep: null | number = null
  /** The turn whose answer an aside or a newer request overtook: its bubbles, by message id, and
   *  when it was overtaken (seconds, the chat's message clock). A bubble is that turn's when it is
   *  one of those messages or began before then (the earlier turn's final answer delivered again
   *  below the new request's row). Never by wording: a new turn may repeat a sentence it still owns. */
  private overtaken: null | { at: number; ids: ReadonlySet<string> } = null
  /** Something written after the overtaken answer has been seen: that answer never comes back. */
  private overtakenSuperseded = false
  private resultEndedAt = 0
  /** The user's current (or last) utterance started over a result the voice was still saying. */
  private overResult = false
  /** Bumped by every user transcript fragment: newer speech makes a pending aside judgement stale. */
  private heard = 0

  /** What of `response` may be voiced: what answers the last spoken correction (afterLastCorrection),
   *  and, given the running `turn`, never an answer an aside overtook (`overtakenByAside`). */
  speakable(response: null | PendingVoiceResponse, turn?: SpeakableTurn): null | PendingVoiceResponse {
    const current = afterLastCorrection(response)

    return current && turn ? this.overtakenByAside(current, turn) : current
  }

  /** Words the voice kept to itself joined the running turn as a note, at Hermes' step `steps`. */
  asideJoined(steps: number | undefined): void {
    this.asideAtStep = steps ?? null
    this.overtaken = null
    this.overtakenSuperseded = false
  }

  /** A new request (or none): no earlier aside bears on it. */
  requestChanged(): void {
    this.asideAtStep = null
    this.overtaken = null
    this.overtakenSuperseded = false
  }

  /** A newer request superseded the turn that wrote `response`: that answer is never voiced for it
   *  (live, the earlier turn's final answer was delivered again below the new request's row, and
   *  read out ahead of the new answer). It rides the new request as context instead
   *  (`unheardAnswerContext`); only if the new turn says nothing is it voiced after all. */
  requestSuperseded(response: null | PendingVoiceResponse): void {
    this.requestChanged()

    if (response?.bubbles.length) {
      this.overtaken = overtakenTurn(response)
    }
  }

  /** Hermes reads a note at its next step. An answer it finished without taking one was written
   *  before it could read the aside, so the gateway runs the aside as a follow-up turn that answers
   *  again ("swap Paris for Rome" gets the Rome answer): the earlier answer is never voiced, and
   *  until that answer is complete nothing of it is. Only when the turn stays over with nothing
   *  newer (no follow-up came, or it wrote nothing) is the earlier answer the answer after all. */
  private overtakenByAside(
    response: PendingVoiceResponse,
    { settled, steps }: SpeakableTurn
  ): null | PendingVoiceResponse {
    if (this.asideAtStep !== null) {
      if (steps !== this.asideAtStep) {
        this.asideAtStep = null
      } else if (response.pending) {
        return null
      } else {
        this.overtaken = overtakenTurn(response)
        this.asideAtStep = null
      }
    }

    const overtaken = this.overtaken

    if (!overtaken) {
      return response
    }

    const bubbles = response.bubbles.filter(
      bubble => !overtaken.ids.has(bubble.id) && !(bubble.startedAt !== undefined && bubble.startedAt < overtaken.at)
    )
    const first = bubbles[0]

    if (first) {
      this.overtakenSuperseded = true

      return { ...response, bubbles, id: first.id, text: bubbles.map(bubble => bubble.text).join('\n\n') }
    }

    if (settled && !this.overtakenSuperseded) {
      this.overtaken = null

      return response
    }

    return null
  }

  /** The user is heard; `continuing` when the fragment extends an utterance already under way. */
  userHeard(continuing: boolean, now: number): void {
    this.heard += 1
    this.overResult =
      (continuing && this.overResult) || this.resultAiring || now - this.resultEndedAt < OVER_RESULT_GRACE_MS
  }

  /** Hermes' result went to the voice to say. */
  resultHandedOff(): void {
    this.resultAiring = true
  }

  voiceSpeaking(speaking: boolean, now: number): void {
    if (!speaking && this.resultAiring) {
      this.resultAiring = false
      this.resultEndedAt = now
    }
  }

  /** Words the voice did not hand off belong to the task while it is open (Hermes on it, or its
   *  result not said yet), when they broke into its result, or when the voice answered them with
   *  a promise of work; anything else the voice handled itself, a status question included. A
   *  judgement newer speech or a newer delegation overtook while it waited for the voice's reply is
   *  dropped: that reply answers them. */
  async concernsTask(text: string, view: AsideView): Promise<boolean> {
    const words = text.split(/\s+/).filter(Boolean).length

    if (words < ASIDE_MIN_WORDS || isVoiceStopCommand(text) || isVoiceStatusQuestion(text)) {
      return false
    }

    if (view.taskOpen() || this.overResult) {
      return true
    }

    const heard = this.heard
    const generation = view.generation()
    const current = () => view.live() && this.heard === heard && view.generation() === generation
    const since = Date.now()
    let reply = ''

    // The voice answers a beat after the user stops: wait for that reply to finish.
    while (Date.now() - since < ASIDE_REPLY_WAIT_MS && current()) {
      await new Promise(resolve => window.setTimeout(resolve, ASIDE_REPLY_POLL_MS))
      reply = voiceReplyAfterUser(view.contextWindow())

      if (reply && !view.speaking() && view.quietFor(Date.now()) >= ASIDE_REPLY_QUIET_MS) {
        break
      }
    }

    return current() && !view.taskOpen() && PROMISED_WORK.test(reply)
  }
}
