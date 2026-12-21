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

/** Openers skipped before a part's first real word ("And about how long…", "Remind me, what…"). */
const OPENERS = new Set('about also and but cool hey me nice now oh ok okay remind so tell then um uh well'.split(' '))
const WH = /^(?:what|what's|whats|who|who's|whom|whose|where|where's|when|when's|why|how|how's|which)$/
/** "Can you find a restaurant": a request phrased as a question, never the voice's to answer. */
const ASKS_FOR_WORK = /^(?:can|could|would|will) (?:you|we)\b|^(?:please|do you mind)\b/
const AUX = /^(?:is|isn't|are|aren't|was|were|do|does|did|can|could|will|would|should|shall|may|might|has|have|am)$/

/** "Hi", "Thanks!", "Hey, quick one to start": words that ask nothing of anyone. */
const REACTIONS = new Set(
  (
    'afternoon all alright awesome bye cheers cool evening first good goodbye got great hello hey hi ' +
    'hiya it later morning nice night no nope ok okay oh one perfect please question quick right see so ' +
    'start sure thank thanks thing to well wow yeah yep yes you'
  ).split(' ')
)

/** Sentences, each kept with its end mark. */
const SENTENCE_RE = /[^.!?;:]+[.!?;:]*/g
/** Parts of an unpunctuated sentence joined by "and" / "also" / "then" ("What's two plus two, and
 *  book a table at Nopa" is two): GPT-Live's input transcript drops the marks that would tell. */
const JOIN_RE = /\b(?:and|also|then)\b/i

/** One thing said each: a sentence that ends in a question mark is one question ("What's the
 *  difference between TCP and UDP?"); any other sentence splits at its joining words. */
function parts(text: string): string[][] {
  return (clean(text).match(SENTENCE_RE) ?? [])
    .flatMap(sentence => (sentence.trim().endsWith('?') ? [sentence] : sentence.split(JOIN_RE)))
    .map(words)
    .filter(part => part.length)
}

/** Every part of the user's words is a question ("What's the tallest mountain in Japan", with or
 *  without the question mark GPT-Live drops) or a greeting or thanks: nothing in them asks for
 *  work ("book a table", "can you find…"), which stays for the request it opens. */
function onlyAsks(text: string): boolean {
  const said = parts(text)

  return (
    said.length > 0 &&
    said.every(spoken => {
      const start = spoken.findIndex(word => !OPENERS.has(word))
      const first = spoken[start] ?? ''
      const asked = (WH.test(first) || AUX.test(first)) && !ASKS_FOR_WORK.test(spoken.slice(start).join(' '))

      return asked || spoken.every(word => REACTIONS.has(word))
    })
  )
}

/** Words below which a voice line reads as an acknowledgement ("Go on.", "I'm all ears."). A
 *  shorter answer ("Mount Fuji.") is taken once the captions file it (`answeredByVoice`). */
const ANSWER_MIN_WORDS = 5

/** The voice answered the user's question itself: they asked one and it replied with a full
 *  sentence that is not a question back or a promise to look it up (the work is the request's). */
function answered(question: Turn | undefined, reply: Turn): boolean {
  const line = clean(reply.text)

  return (
    question?.speaker === 'user' &&
    onlyAsks(question.text) &&
    !line.endsWith('?') &&
    !promisesWork(line) &&
    line.split(' ').length >= ANSWER_MIN_WORDS
  )
}

/** The voice handled the user's words ending at `filed` itself: the captions filed them as "You
 *  said" (the voice replied, and no hand-off or more words came within the grace), they asked
 *  nothing but questions or greetings (`onlyAsks`), and its reply in `context` answered them, a
 *  greeting back or a short answer alike. A question back ("Book a table" / "Which day?"), a
 *  promise to look it up, or any part that asks for work ("What's two plus two, and book a table at
 *  Nopa" / "Four.") leaves the whole utterance for the request it opens. */
export function answeredByVoice(context: LiveTranscriptFragment[], filed: LiveTranscriptFragment): boolean {
  const at = context.indexOf(filed)
  let start = at
  let end = at + 1

  while (start > 0 && context[start - 1].speaker === 'user') {
    start--
  }

  while (end < context.length && context[end].speaker === 'assistant') {
    end++
  }

  const text = (fragments: LiveTranscriptFragment[]) => clean(fragments.map(fragment => fragment.text).join(''))
  const reply = text(context.slice(at + 1, end))

  return (
    at >= 0 &&
    onlyAsks(text(context.slice(start, at + 1))) &&
    Boolean(reply) &&
    !reply.endsWith('?') &&
    !promisesWork(reply)
  )
}

/** Turn transcript fragments into the Hermes turn: `prompt` is what the user
 *  said for this request (the persisted user row), `context` the recent spoken
 *  exchange that rides the model input only (see speech/voice/live.py). `said`
 *  is the user's words alone, and so is `prompt`: '' when there are none, never
 *  the transcript (GPT-Live opens hand-offs for monologues of its own, and its
 *  lines filed as the request were answered as the user's). `delegatedThrough` is the last user fragment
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

  return { context: transcript, prompt, said: prompt, through }
}

/**
 * What a delegation's turn says. Once the transport has every word the user said (`settled`), the
 * chat shows those words and the voice's restated `request` rides the model-only context as an
 * extra line; until then the request stands in for them. With neither, the prompt is '' and no
 * turn is filed: a hand-off carries only words the user's input transcription produced.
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

/** When a hand-off was made. `at`: on the call's clock, when the transport's fragments say when
 *  their words were spoken (`VoiceLiveTransport.spokenClockNow`); null when their times are only
 *  arrival times. `after`: the newest fragment then. `worded`: it carried user words of its own. */
export interface HandOffMark {
  after: LiveTranscriptFragment | null
  at: null | number
  worded: boolean
}

export function handOffMark(context: LiveTranscriptFragment[], at: null | number, worded: boolean): HandOffMark {
  return { after: context.at(-1) ?? null, at, worded }
}

const userWords = (fragment: LiveTranscriptFragment) => fragment.speaker === 'user' && Boolean(fragment.text.trim())

/** Whether the user words after `owned` were SPOKEN after the hand-off `mark` was made: speech
 *  timing decides, never the order transcripts arrived in (Gemini answers a tool call before it
 *  transcribes the words, so an utterance's transcript can land after its own hand-off). With no
 *  speech timing, words that arrived after the hand-off count, except the first user turn to
 *  arrive after a hand-off made with no words of its own: that is its utterance, transcribed late. */
export function newUserSpeech(
  context: LiveTranscriptFragment[],
  owned: LiveTranscriptFragment | null,
  mark: HandOffMark | null
): boolean {
  const heard = context.slice((owned ? context.lastIndexOf(owned) : -1) + 1).filter(userWords)

  if (!heard.length || !mark) {
    return heard.length > 0
  }

  const { at } = mark

  if (at !== null) {
    return heard.some(fragment => fragment.endMs > at)
  }

  const arrived = context.slice((mark.after ? context.lastIndexOf(mark.after) : -1) + 1)
  // The hand-off's own late utterance: its first user turn (no voice line between its fragments).
  const lateStart = mark.worded ? -1 : arrived.findIndex(userWords)
  const lateEnd = lateStart < 0 ? -1 : arrived.findIndex((fragment, i) => i > lateStart && fragment.speaker !== 'user')
  const late = lateStart < 0 ? [] : arrived.slice(lateStart, lateEnd < 0 ? undefined : lateEnd)

  return heard.some(fragment => arrived.includes(fragment) && !late.includes(fragment))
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
