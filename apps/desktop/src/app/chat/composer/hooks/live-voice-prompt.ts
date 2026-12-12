import type { LiveTranscriptFragment } from '@/lib/voice-live'

/** The Hermes turn a live voice delegation becomes, read off the call's transcript. */

const BACKCHANNEL_MAX_WORDS = 3
/** Words a backchannel is made of: "Nine PM." is as short, but it answers the user. */
const BACKCHANNEL_WORDS = new Set([
  'ah',
  'alright',
  'all',
  'got',
  'gotcha',
  'hmm',
  'i',
  'it',
  'mhm',
  'mm',
  'mm-hmm',
  'ok',
  'okay',
  'right',
  'see',
  'sure',
  'uh-huh',
  'yeah',
  'yep',
  'yes'
])

/** A short acknowledgement the voice model makes while the user is still talking. */
function isBackchannel(text: string): boolean {
  const words = text.toLowerCase().match(/[a-z'-]+/g) ?? []

  return words.length <= BACKCHANNEL_MAX_WORDS && words.every(word => BACKCHANNEL_WORDS.has(word))
}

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

/** Turn transcript fragments into the Hermes turn: `prompt` is what the user
 *  last said (the persisted user row), `context` the recent spoken exchange
 *  that rides the model input only (see speech/voice/live.py). `said` is the
 *  user's words alone ('' when there are none: `prompt` then falls back to
 *  the transcript's tail). `delegatedThrough` is the last user fragment an
 *  earlier delegation took: its words and everything before belong to that
 *  request, never this one; `through` is the one this delegation takes. */
export function delegationPrompt(
  context: LiveTranscriptFragment[],
  delegatedThrough: LiveTranscriptFragment | null = null
): { context: string; prompt: string; said: string; through: LiveTranscriptFragment | null } {
  const turns = mergeTurns(context)
  const fresh = delegatedThrough ? mergeTurns(context.slice(context.lastIndexOf(delegatedThrough) + 1)) : turns

  // The request is every user turn since the assistant last said something substantive: a long
  // spoken list is split by backchannels ("Mm-hmm.", "Okay.") and taking only the final user turn
  // dropped its beginning.
  const requestParts: string[] = []

  for (let i = fresh.length - 1; i >= 0; i--) {
    const turn = fresh[i]
    const text = turn.text.replace(/\s+/g, ' ').trim()

    if (turn.speaker === 'user') {
      if (text) {
        requestParts.unshift(text)
      }
    } else if (requestParts.length && !isBackchannel(text)) {
      break
    }
  }

  const prompt = requestParts.join(' ')

  const transcript = turns
    .map(turn => `${turn.speaker === 'user' ? 'User' : 'Voice assistant'}: ${turn.text.replace(/\s+/g, ' ').trim()}`)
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
