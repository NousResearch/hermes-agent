import type { LiveTranscriptFragment } from '@/lib/voice-live'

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

/** Words below which a voice line reads as an acknowledgement ("Go on.", "Got it, keep going."). */
const ANSWER_MIN_WORDS = 5

const clean = (text: string) => text.replace(/\s+/g, ' ').trim()

/** The voice answered the user's question itself: they asked one and it replied with a full
 *  sentence, not a question back. */
function answered(question: Turn | undefined, reply: Turn): boolean {
  const line = clean(reply.text)

  return (
    question?.speaker === 'user' &&
    clean(question.text).endsWith('?') &&
    !line.endsWith('?') &&
    line.split(' ').length >= ANSWER_MIN_WORDS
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
 *  "17 times 23 is 391.") was the voice's to handle, and what came before it is
 *  not this request's. When unsure, the words stay in: a request missing its
 *  first half is the worse failure. */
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
