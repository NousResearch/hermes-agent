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

/** Turn transcript fragments into the Hermes turn: `prompt` is what the user
 *  said for this request (the persisted user row), `context` the recent spoken
 *  exchange that rides the model input only (see speech/voice/live.py). `said`
 *  is the user's words alone ('' when there are none: `prompt` then falls back
 *  to the transcript's tail). `delegatedThrough` is the last user fragment an
 *  earlier delegation took; `through` is the one this delegation takes.
 *
 *  The request is every user word after `delegatedThrough`: only Hermes taking
 *  the user's words bounds a request, never a line the voice spoke. A realtime
 *  socket answers each pause in the user's speech with a full response, so
 *  "Go on." mid-request and "Nine PM." after a question the voice answered
 *  arrive as the same events, and no reading of the voice's words can tell
 *  them apart. Each user word therefore lands in exactly one Hermes turn. */
export function delegationPrompt(
  context: LiveTranscriptFragment[],
  delegatedThrough: LiveTranscriptFragment | null = null
): { context: string; prompt: string; said: string; through: LiveTranscriptFragment | null } {
  const turns = mergeTurns(context)
  const fresh = delegatedThrough ? mergeTurns(context.slice(context.lastIndexOf(delegatedThrough) + 1)) : turns

  const requestParts = fresh
    .filter(turn => turn.speaker === 'user')
    .map(turn => turn.text.replace(/\s+/g, ' ').trim())
    .filter(Boolean)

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