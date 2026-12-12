import type { LiveTranscriptFragment } from '@/lib/voice-live'

/** The Hermes turn a live voice delegation becomes, read off the call's transcript. */

const BACKCHANNEL_MAX_WORDS = 3

/** A short acknowledgement the voice model makes while the user is still talking. */
function isBackchannel(text: string): boolean {
  return text.split(' ').filter(Boolean).length <= BACKCHANNEL_MAX_WORDS
}

/** Turn transcript fragments into the Hermes turn: `prompt` is what the user
 *  last said (the persisted user row), `context` the recent spoken exchange
 *  that rides the model input only (see speech/voice/live.py). `said` is the
 *  user's words alone ('' when there are none: `prompt` then falls back to
 *  the transcript's tail). */
export function delegationPrompt(context: LiveTranscriptFragment[]): { context: string; prompt: string; said: string } {
  const turns: Array<{ speaker: 'assistant' | 'user'; text: string }> = []

  for (const fragment of context) {
    const last = turns.at(-1)

    if (last && last.speaker === fragment.speaker) {
      last.text += fragment.text
    } else {
      turns.push({ speaker: fragment.speaker, text: fragment.text })
    }
  }

  // The request is every user turn since the assistant last said something substantive: a long
  // spoken list is split by backchannels ("Mm-hmm.", "Okay.") and taking only the final user turn
  // dropped its beginning.
  const requestParts: string[] = []

  for (let i = turns.length - 1; i >= 0; i--) {
    const turn = turns[i]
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

  return { context: transcript, prompt: prompt || transcript.slice(-400), said: prompt }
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
  const restatement = own && restated && restated !== own ? `\nVoice assistant's restatement of the request: ${restated}` : ''

  return { prompt: own || restated || heard.prompt, restatement }
}
