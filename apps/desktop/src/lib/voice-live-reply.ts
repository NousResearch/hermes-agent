import { sanitizeTextForSpeech } from './speech-text'
import { SENTENCE_END_CHARS } from './voice-reply-length'

/**
 * Hermes' reply as the sentences a live voice is handed. The reply is read from the chat on every
 * tick and is not append-only: a steer seals the interrupted partial answer and the redirected one
 * follows it, and a new chat re-homes its first turn. So what has been said is a ledger of
 * sentences, never a character offset into text that can change under it.
 */

// A sentence is complete at terminal punctuation (optionally closed by a quote or bracket).
const SENTENCE_END_RE = new RegExp(`[${SENTENCE_END_CHARS}]["'”’)\\]]*$`)
const SENTENCE_SPLIT_RE = new RegExp(`(?<=[${SENTENCE_END_CHARS}]["'”’)\\]]*)\\s+`)

export interface ReplyState {
  /** The turn has stopped writing (not pending, not busy). */
  final: boolean
  /** ...and has stayed stopped long enough that it is not a busy flicker. */
  sealed: boolean
}

/** The reply's speakable sentences, in order. A paragraph break ends a sentence, so every paragraph
 *  before the last is spoken whole, whatever it ends with (a quote, a bracket, a list item, nothing).
 *  Only the trailing paragraph may still be streaming: its last sentence waits for the turn to stop
 *  and for its end, and an unpunctuated ending is spoken once the turn is sealed. */
export function replySentences(text: string, { final, sealed }: ReplyState): string[] {
  const paragraphs = text.split(/\n{2,}/)
  const last = paragraphs.length - 1

  return paragraphs.flatMap((paragraph, index) => {
    const parts = sanitizeTextForSpeech(paragraph)
      .split(SENTENCE_SPLIT_RE)
      .map(part => part.trim())
      .filter(Boolean)

    const tail = parts.at(-1)

    if (index < last || tail === undefined || (final && (sealed || SENTENCE_END_RE.test(tail)))) {
      return parts
    }

    return parts.slice(0, -1)
  })
}

/** The sentences to hand over now. A completed answer (`completed`: the turn stopped writing) whose
 *  last sentence has no end mark waits, whole, for the turn to settle: one hand-off, not its
 *  sentences now and its tail later. */
export function replyHandOff(text: string, state: ReplyState, completed: boolean): string[] {
  const sentences = replySentences(text, state)

  if (completed && !state.sealed && replySentences(text, { final: true, sealed: true }).length > sentences.length) {
    return []
  }

  return sentences
}

const UNHEARD_MAX_CHARS = 1_500

/** The line a superseding request carries when the previous task's finished answer was never
 *  spoken (it waited for quiet and the user spoke first): Hermes decides whether the new request
 *  builds on it ("also say whether each has a throttle") or replaces it ("check Rome instead"). */
export function unheardAnswerContext(unheard: readonly string[]): string {
  const text = unheard.join(' ').slice(0, UNHEARD_MAX_CHARS)

  return (
    `[Not heard yet: the previous task had finished, but this part of its answer was never spoken to ` +
    `the user: "${text}". If the new request adds to or follows from that task, your reply must ` +
    `include that result; if it replaces the task, ignore it.]`
  )
}

/** Which sentences the voice was already handed, counted, so a sentence a new answer repeats is
 *  still said again. */
export class SpokenLedger {
  private readonly counts = new Map<string, number>()

  get empty(): boolean {
    return this.counts.size === 0
  }

  /** The sentences not yet handed over, in order. */
  unsaid(sentences: readonly string[]): string[] {
    const seen = new Map<string, number>()

    return sentences.filter(sentence => {
      const nth = (seen.get(sentence) ?? 0) + 1
      seen.set(sentence, nth)

      return nth > (this.counts.get(sentence) ?? 0)
    })
  }

  mark(sentences: readonly string[]): void {
    for (const sentence of sentences) {
      this.counts.set(sentence, (this.counts.get(sentence) ?? 0) + 1)
    }
  }

  /** Handed over but never voiced: these count as unsaid again. */
  unmark(sentences: readonly string[]): void {
    for (const sentence of sentences) {
      const count = (this.counts.get(sentence) ?? 0) - 1

      if (count > 0) {
        this.counts.set(sentence, count)
      } else {
        this.counts.delete(sentence)
      }
    }
  }

  clear(): void {
    this.counts.clear()
  }
}
