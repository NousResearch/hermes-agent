import type { LiveTranscriptFragment } from '@/lib/voice-live'
import { promisesWork } from '@/lib/voice-live-promise'

/** The Hermes turn a live voice delegation becomes, read off the call's transcript. */

type Turn = { speaker: 'assistant' | 'user'; text: string }

function mergeTurns(fragments: LiveTranscriptFragment[]): Turn[] {
  const turns: Turn[] = []

  for (const fragment of fragments) {
    const last = turns.at(-1)

    if (last && last.speaker === fragment.speaker) {
      last.text += fragment.text
    } else {
      turns.push({ speaker: fragment.speaker, text: fragment.text })
    }
  }

  return turns
}

const clean = (text: string) => text.replace(/\s+/g, ' ').trim()

const words = (text: string) =>
  clean(text)
    .toLowerCase()
    .replace(/[’‘]/g, "'")
    .split(/[^\p{L}\p{N}'-]+/u)
    .filter(Boolean)

/** Openers skipped before a clause's first real word ("And about how long…", "Hey, quick question:"). */
const OPENERS = new Set('about also and but cool hey nice now oh ok okay so then um uh well'.split(' '))
const WH = /^(?:what|what's|whats|who|who's|whom|whose|where|where's|when|when's|why|how|how's|which)$/
/** "Can you find a restaurant": a request phrased as a question, never the voice's to answer. */
const ASKS_FOR_WORK = /^(?:can|could|would|will) (?:you|we)\b|^(?:please|do you mind)\b/
const AUX = /^(?:is|isn't|are|aren't|was|were|do|does|did|can|could|will|would|should|shall|may|might|has|have|am)$/

/** The user asked something. GPT-Live's input transcript drops the question mark ("What's the
 *  tallest mountain in Japan"), so a clause that opens with a question word counts too. */
function asks(text: string): boolean {
  if (clean(text).endsWith('?')) {
    return true
  }

  return clean(text)
    .split(/[.,;:!]/)
    .some(clause => {
      const spoken = words(clause)
      const start = spoken.findIndex(word => !OPENERS.has(word))
      const first = spoken[start] ?? ''

      return (WH.test(first) || AUX.test(first)) && !ASKS_FOR_WORK.test(spoken.slice(start).join(' '))
    })
}

/** Words below which a voice line reads as an acknowledgement ("Go on.", "I'm all ears."). A
 *  shorter answer ("Mount Fuji.") is taken once the captions file it (`answeredByVoice`). */
const ANSWER_MIN_WORDS = 5

/** The voice answered the user's question itself: they asked one and it replied with at least
 *  `minWords` words that are not a question back or a promise to look it up (the work is the
 *  request's). */
function answered(question: Turn | undefined, reply: Turn, minWords = ANSWER_MIN_WORDS): boolean {
  const line = clean(reply.text)

  return (
    question?.speaker === 'user' &&
    asks(question.text) &&
    Boolean(line) &&
    !line.endsWith('?') &&
    !promisesWork(line) &&
    line.split(' ').length >= minWords
  )
}

/** The voice answered the user's words ending at `filed` (their question, then its reply in
 *  `context`), however short the answer: the captions filed that exchange as "You said" with no
 *  hand-off, so those words are the voice's. A question back ("Book a table" / "Which day?") or a
 *  promise leaves them for the request they open. */
export function answeredByVoice(context: LiveTranscriptFragment[], filed: LiveTranscriptFragment): boolean {
  const at = context.indexOf(filed)
  let start = at

  while (start > 0 && context[start - 1].speaker === 'user') {
    start--
  }

  let end = at + 1

  while (end < context.length && context[end].speaker === 'assistant') {
    end++
  }

  const text = (fragments: LiveTranscriptFragment[]) => fragments.map(fragment => fragment.text).join('')

  return (
    at >= 0 &&
    answered(
      { speaker: 'user', text: text(context.slice(start, at + 1)) },
      { speaker: 'assistant', text: text(context.slice(at + 1, end)) },
      1
    )
  )
}

/** Turn transcript fragments into the Hermes turn: `prompt` is what the user
 *  said for this request (the persisted user row), `context` the recent spoken
 *  exchange that rides the model input only (see speech/voice/live.py). `said`
 *  is the user's words alone ('' when there are none: `prompt` then falls back
 *  to the transcript's tail). `delegatedThrough` is the last user fragment
 *  someone already handled (an earlier delegation, a card answer, a cancel, a
 *  status question the voice answered); `through` is the one this turn takes.
 *
 *  The request is the user's words after `delegatedThrough` that nobody
 *  handled. A realtime socket answers each pause in the user's speech with a
 *  full response, so a voice line alone never ends a request: "Go on." mid-
 *  request and "Nine PM." arrive as the same events. Only a question the user
 *  asked and the voice answered in a full sentence ("What's 17 times 23?" /
 *  "17 times 23 is 391.", with or without the question mark) was the voice's to
 *  handle, and what came before it is not this request's. A shorter answer is
 *  taken when the captions file it as "You said" (`answeredByVoice`).
 *  When unsure, the words stay in: a request missing its first half is the
 *  worse failure. */
export function delegationPrompt(
  context: LiveTranscriptFragment[],
  delegatedThrough: LiveTranscriptFragment | null = null
): { context: string; prompt: string; said: string; through: LiveTranscriptFragment | null } {
  const turns = mergeTurns(context)
  const fresh = delegatedThrough ? mergeTurns(context.slice(context.lastIndexOf(delegatedThrough) + 1)) : turns

  const requestParts: string[] = []

  for (let i = fresh.length - 1; i >= 0; i--) {
    const turn = fresh[i]

    if (turn.speaker === 'user') {
      if (clean(turn.text)) {
        requestParts.unshift(clean(turn.text))
      }
    } else if (requestParts.length && answered(fresh[i - 1], turn)) {
      break
    }
  }

  const prompt = requestParts.join(' ')

  const transcript = turns
    .map(turn => `${turn.speaker === 'user' ? 'User' : 'Voice assistant'}: ${clean(turn.text)}`)
    .filter(line => !line.endsWith(': '))
    .join('\n')

  const through = context.findLast(fragment => fragment.speaker === 'user') ?? delegatedThrough

  return { context: transcript, prompt: prompt || transcript.slice(-400), said: prompt, through }
}

/**
 * What a delegation's turn says. Once the transport has every word the user said (`settled`), the
 * chat shows those words and the voice's restated `request` rides the model-only context as an
 * extra line; until then the request stands in for them, and with neither, the transcript does.
 */
export function delegationTurn(
  heard: { prompt: string; said: string },
  request: string | undefined,
  settled: boolean
): { prompt: string; restatement: string } {
  const restated = request?.trim() ?? ''
  const own = settled ? heard.said : ''
  const restatement =
    own && restated && restated !== own ? `\nVoice assistant's restatement of the request: ${restated}` : ''

  return { prompt: own || restated || heard.prompt, restatement }
}

/** An engine's request in comparable form (case, punctuation and spacing are not what was
 *  asked); null when it named none. */
export function requestKey(request: string | undefined): null | string {
  const key = (request ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()

  return key || null
}
