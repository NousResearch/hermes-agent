import { describe, expect, it } from 'vitest'

import type { LiveTranscriptFragment } from '@/lib/voice-live'

import { delegationPrompt } from './live-voice-prompt'

const user = (text: string, at: number): LiveTranscriptFragment => ({
  endMs: at + 100,
  speaker: 'user',
  startMs: at,
  text: `${text} `
})

const voice = (text: string, at: number): LiveTranscriptFragment => ({
  endMs: at + 100,
  speaker: 'assistant',
  startMs: at,
  text
})

const ACKNOWLEDGEMENTS = [
  'Go on.',
  "I'm listening.",
  'Right.',
  'Okay, go ahead.',
  'Mm.',
  'Got it, keep going.',
  'Mm-hmm.',
  'Sure, what else?',
  'Nine PM.'
]

const REQUEST_PARTS = [
  ["Check tomorrow's forecast", 'and find three trails'],
  ['Book a table for two', 'somewhere quiet', 'near the office'],
  ['Remind me at nine', 'to call mom']
]

describe('delegationPrompt: request boundaries', () => {
  it('Greptile repro: "Go on." between the halves of a first request keeps both', () => {
    const { prompt } = delegationPrompt([
      user("Check tomorrow's forecast", 0),
      voice('Go on.', 200),
      user('and find three trails', 400)
    ])

    expect(prompt).toBe("Check tomorrow's forecast and find three trails")
  })

  it('no voice line, whatever it says and wherever it falls, cuts the request', () => {
    for (const parts of REQUEST_PARTS) {
      for (const first of ACKNOWLEDGEMENTS) {
        for (const second of ACKNOWLEDGEMENTS) {
          const context: LiveTranscriptFragment[] = [voice('Anything else?', 0)]

          parts.forEach((part, index) => {
            if (index > 0) {
              context.push(voice(index % 2 ? first : second, 1_000 * index - 200))
            }

            context.push(user(part, 1_000 * index))
          })

          expect(delegationPrompt(context).prompt, JSON.stringify(context)).toBe(parts.join(' '))
        }
      }
    }
  })

  it("a user's short answer to the voice's own question is part of the request", () => {
    const { prompt } = delegationPrompt([
      user('Book me a table', 0),
      voice('For what time?', 200),
      user('Nine PM.', 400)
    ])

    expect(prompt).toBe('Book me a table Nine PM.')
  })

  it('across delegations each user word lands in exactly one request, in order', () => {
    for (const ack of ACKNOWLEDGEMENTS) {
      const transcript: LiveTranscriptFragment[] = []
      const requests: string[] = []
      let through: LiveTranscriptFragment | null = null

      REQUEST_PARTS.forEach((parts, request) => {
        parts.forEach((part, index) => {
          const at = request * 10_000 + index * 1_000
          transcript.push(user(part, at), voice(ack, at + 500))
        })

        const heard = delegationPrompt(transcript, through)
        requests.push(heard.said)
        through = heard.through
      })

      expect(requests).toEqual(REQUEST_PARTS.map(parts => parts.join(' ')))
    }
  })
})
