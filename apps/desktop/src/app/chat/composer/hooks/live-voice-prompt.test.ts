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

  it('a question the voice answered in full is not this request: small talk never joins it', () => {
    const { prompt } = delegationPrompt([
      user("Quick one: what's seventeen times twenty-three?", 0),
      voice('17 times 23 is 391.', 200),
      user("What's the weather like in Paris right now?", 400)
    ])

    expect(prompt).toBe("What's the weather like in Paris right now?")
  })

  it('only a full answer to a question cuts: acknowledgements and questions back keep the request whole', () => {
    const QUESTIONS = ["What's seventeen times twenty-three?", 'Is it going to rain?', 'How tall is Everest?']
    const ANSWERS = ['17 times 23 is 391.', 'No, it stays dry all day.', 'Everest is 8,849 meters tall.']

    for (const parts of REQUEST_PARTS) {
      for (const question of QUESTIONS) {
        for (const answer of ANSWERS) {
          for (const ack of ACKNOWLEDGEMENTS) {
            const context: LiveTranscriptFragment[] = [user(question, 0), voice(answer, 200)]

            parts.forEach((part, index) => {
              if (index > 0) {
                context.push(voice(ack, 1_000 * index + 500))
              }

              context.push(user(part, 1_000 * (index + 1)))
            })

            expect(delegationPrompt(context).prompt, JSON.stringify(context)).toBe(parts.join(' '))
          }
        }

        // The voice asked back or only acknowledged: the question is still the user's request.
        for (const ack of ACKNOWLEDGEMENTS) {
          const context = [user(question, 0), voice(ack, 200), user(parts[0], 400)]

          expect(delegationPrompt(context).prompt, JSON.stringify(context)).toBe(`${question} ${parts[0]}`)
        }
      }
    }
  })
})
