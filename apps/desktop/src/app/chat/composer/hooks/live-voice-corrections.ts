import type { LiveTranscriptFragment } from '@/lib/voice-live'
import { isVoiceStopCommand } from '@/lib/voice-stop-word'

/**
 * What a live voice call does with the user's corrections to the task Hermes is on: where a steer
 * cuts the answer it redirects (so the abandoned answer is never read out), and whether words the
 * voice did not hand off concern the task. State, rules and timers only; the conversation hook
 * (use-voice-live-conversation.ts) wires them to React and the transport.
 */

export interface PendingVoiceResponse {
  /** The reply's bubbles in order (`text` is them joined on a blank line). */
  bubbles: readonly { id: string; text: string }[]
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
/** A redirect cancels the model request it lands in, so the old direction writes for at most about
 *  a round trip after the steer; the redirected answer needs a fresh model request. A bubble that
 *  first shows later than this is the redirected answer. */
const OLD_WORDS_GRACE_MS = 1_000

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

/** The part of the reply after the bubble a steer cut off. The cut bubble is tracked by id, so the
 *  words it still gains before the redirect seals it are never voiced either; nor is anything above
 *  it (the answer the user steered away from). Null when nothing follows it yet. */
export function afterSteerCut(
  response: null | PendingVoiceResponse,
  cutId: null | string
): null | PendingVoiceResponse {
  const cut = cutId && response ? response.bubbles.findIndex(bubble => bubble.id === cutId) : -1

  if (!response || cut < 0) {
    return response
  }

  const bubbles = response.bubbles.slice(cut + 1)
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

export class LiveVoiceCorrections {
  /** The bubble the last steer cut off; once that reply is consumed it matches nothing. */
  private cutId: null | string = null
  /** A redirect not yet accepted: whatever the old turn writes meanwhile is still the abandoned answer. */
  private steering: null | { at: number; firstSeen: Map<string, number>; known: Set<string> } = null
  /** Hermes' result was handed to the voice and it has not finished saying it yet. */
  private resultAiring = false
  private resultEndedAt = 0
  /** The user's current (or last) utterance started over a result the voice was still saying. */
  private overResult = false
  /** Bumped by every user transcript fragment: newer speech makes a pending aside judgement stale. */
  private heard = 0

  get steerPending(): boolean {
    return this.steering !== null
  }

  /** What of `response` may be voiced: nothing while a redirect is pending, else what follows the cut. */
  speakable(response: null | PendingVoiceResponse): null | PendingVoiceResponse {
    return afterSteerCut(response, this.cutId)
  }

  /** A steer was sent: the reply streaming now (its bubble, whatever it still gains, and everything
   *  above it) is the interrupted one. */
  steerSent(response: null | PendingVoiceResponse, now: number): void {
    const last = response?.bubbles.at(-1)?.id ?? null
    this.cutId = last ?? this.cutId
    this.steering = { at: now, firstSeen: new Map(), known: new Set(this.ids(response)) }
  }

  /** While a redirect is pending: note when each new bubble first shows. */
  observe(response: null | PendingVoiceResponse, now: number): void {
    const steering = this.steering

    if (!steering) {
      return
    }

    for (const id of this.ids(response)) {
      if (!steering.known.has(id) && !steering.firstSeen.has(id)) {
        steering.firstSeen.set(id, now)
      }
    }
  }

  /** The redirect was answered. Accepted, the cut stays on the interrupted reply, extended only over
   *  bubbles the old direction wrote as the redirect landed: a redirected answer that showed before
   *  the acknowledgement is voiced. */
  steerSettled(accepted: boolean, response: null | PendingVoiceResponse, now: number): void {
    const steering = this.steering
    this.observe(response, now)
    this.steering = null

    if (!accepted || !steering) {
      return
    }

    const oldWords = [...steering.firstSeen].filter(([, seenAt]) => seenAt - steering.at <= OLD_WORDS_GRACE_MS)
    this.cutId = oldWords.at(-1)?.[0] ?? this.cutId
  }

  /** A newer request replaced the redirect: nothing is pending any more. */
  steerDropped(): void {
    this.steering = null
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
   *  a promise of work; anything else the voice handled itself. A judgement newer speech or a newer
   *  delegation overtook while it waited for the voice's reply is dropped: that reply answers them. */
  async concernsTask(text: string, view: AsideView): Promise<boolean> {
    if (text.split(/\s+/).filter(Boolean).length < ASIDE_MIN_WORDS || isVoiceStopCommand(text)) {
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

  private ids(response: null | PendingVoiceResponse): string[] {
    return response?.bubbles.map(bubble => bubble.id) ?? []
  }
}
