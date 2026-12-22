import { SENTENCE_END_CHARS } from '@/lib/voice-reply-length'

import { textFromUnknown } from './text-coerce'
import type { ChatMessagePart } from './types'

/**
 * What a live voice is handed of a turn while it still runs (`collectUnspokenTurnSpeech`'s
 * `answerOnly`). The answer is the text after the turn's last tool call, but a working note streams
 * in before the tool call it introduces, so running text is only handed once it is likely the
 * answer: every tool call the turn made has returned, and that text holds at least two sealed
 * sentences (a sentence end with more text after it, or ending the text). It is cut after its last
 * sealed sentence, and the reply's own hold (`replySentences`) keeps that newest sentence back. A note of a further
 * round can still leak, by up to its sealed sentences but the newest.
 */

export interface UnspokenAnswer {
  correction: number
  id: string
  startedAt?: number
  text: string
}

// A sentence end with more text after it, or ending the text: a finished sentence is not held back
// here (the reply's own hold keeps the newest one), only an unfinished tail is.
const SEALED_RE = new RegExp(`[${SENTENCE_END_CHARS}]["'”’)\\]]*(?:\\s+(?=\\S)|\\s*$)|\\n{2,}(?=\\S)`, 'g')

/** Reads `text` forward: whether an index (each one at or after the last asked) lies inside an
 *  inline code span, a code fence or a markdown link (its text or its target), open or closed. The
 *  speech sanitizer rewrites those whole (a span loses its backticks, a link its target), so a cut
 *  inside one hands over words the finished answer does not speak that way: it says them again. */
function spanReader(text: string): (index: number) => boolean {
  let at = 0
  let code = 0 // the length of the backtick run that opened the code in force (0: none)
  let link: 'target' | 'text' | null = null

  return index => {
    while (at < index) {
      const char = text[at]
      let run = 1

      while (char === '`' && text[at + run] === '`') {
        run += 1
      }

      if (char === '`') {
        code = code === 0 ? run : code === run ? 0 : code
      } else if (code === 0 && char === '[' && link !== 'target') {
        link = 'text'
      } else if (code === 0 && char === ']' && link === 'text') {
        link = text[at + 1] === '(' ? 'target' : null
      } else if ((char === ')' && link === 'target') || (char === '\n' && text[at + 1] === '\n')) {
        link = null
      }

      at += run
    }

    return code !== 0 || link !== null
  }
}

/** Where the text's last sealed sentence ends, and how many sealed sentences it holds. A sentence
 *  end inside a code span or a link is no cut (`spanReader`): what is handed over before the turn
 *  ends is always the start of what its finished answer speaks. */
function sealed(text: string): { count: number; end: number } {
  const inSpan = spanReader(text)
  let count = 0
  let end = 0

  for (const match of text.matchAll(SEALED_RE)) {
    if (inSpan(match.index)) {
      continue
    }

    count += 1
    end = match.index + match[0].length
  }

  return { count, end }
}

/** The running turn's answer bubbles to hand over now (see the module comment). */
export function runningAnswer(answers: UnspokenAnswer[], toolsOpen: boolean): UnspokenAnswer[] {
  const last = answers.at(-1)

  if (toolsOpen || !last || sealed(answers.map(bubble => bubble.text).join('\n\n')).count < 2) {
    return []
  }

  const cut = last.text.slice(0, sealed(last.text).end).trimEnd()
  const earlier = answers.slice(0, -1)

  return sealed(last.text).count ? [...earlier, { ...last, text: cut }] : earlier
}

/** A tool call in these parts that has not returned yet. */
export function toolOpen(parts: ChatMessagePart[]): boolean {
  return parts.some(
    part => part.type === 'tool-call' && part.result === undefined && !('completedAt' in part && part.completedAt)
  )
}

/** The parts' text for speech: a tool call or a different stored row between two text parts is a
 *  paragraph break (reasoning between them is not: the stored row rebuilds that text as one part). A turn re-read from its stored rows folds them into one bubble whose display text
 *  runs them together ("step 1.Working on step 2."), which would read as new sentences. */
export function speechPartsText(parts: ChatMessagePart[]): string {
  let text = ''
  let previousRow: number | undefined
  let broken = false

  for (const part of parts) {
    if (part.type !== 'text') {
      // A tool call is a response boundary; reasoning can sit inside one public sentence.
      broken ||= part.type === 'tool-call'

      continue
    }

    const rowChanged = part.sourceRowId !== undefined && previousRow !== undefined && part.sourceRowId !== previousRow
    text += text && (broken || rowChanged) ? `\n\n${textFromUnknown(part.text)}` : textFromUnknown(part.text)
    previousRow = part.sourceRowId ?? previousRow
    broken = false
  }

  return text
}
