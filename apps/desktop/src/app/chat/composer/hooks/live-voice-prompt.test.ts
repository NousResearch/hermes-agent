import { describe, expect, it } from 'vitest'

import { type LiveTranscriptFragment, transcriptWindow } from '@/lib/voice-live'

import { answeredByVoice, delegationPrompt } from './live-voice-prompt'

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

/** The voice only listening: no answer in it. */
const ACKNOWLEDGEMENTS_ONLY = ACKNOWLEDGEMENTS.filter(line => line !== 'Nine PM.')

const REQUEST_PARTS = [
  ["Check tomorrow's forecast", 'and find three trails'],
  ['Book a table for two', 'somewhere quiet', 'near the office'],
  ['Remind me at nine', 'to call mom']
]

describe('delegationPrompt: request boundaries', () => {
  it("a long silence in the user's own speech ends the request, whatever was said around it", () => {
    const LATER = 30 * 60_000
    const old = [user('Delete the old drafts, no, never mind.', 0), voice('Okay.', 1_000)]
    const ask = user('How tall is Everest?', LATER)

    for (const between of [[], [user('Thanks.', 2_000)], [user('never mind.', 500)], [voice('Still here.', LATER - 1_000)]]) {
      expect(delegationPrompt(transcriptWindow([...old, ...between, ask])).prompt).toBe('How tall is Everest?')
    }

    // A hand-off the voice opens on its own, long after the user's last word.
    expect(delegationPrompt(transcriptWindow([...old, voice('Let me look at that.', LATER)])).prompt).toBe('')
    // The voice answered the question alone.
    expect(answeredByVoice(transcriptWindow([old[0], ask, voice('8,849 meters.', LATER + 500)]), ask)).toBe(true)
    // Under the limit nothing is cut.
    expect(delegationPrompt([user('Book a table', 0), voice('Go on.', 1_000), user('for two', 290_000)]).prompt).toBe(
      'Book a table for two'
    )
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

  // GPT-Live's input transcript ends a spoken question with no question mark: live takes voc7 and
  // ack1-04 handed Hermes every exchange the voice had already answered, shown again in its row.
  it('live repro: a question GPT-Live transcribed without "?" and answered in full is not this request', () => {
    const { prompt } = delegationPrompt([
      user("Hey, quick question. What's the tallest mountain in Japan", 0),
      voice('Mount Fuji, at 3,776 meters.', 200),
      user('Nice. Can you look up the weather at Mount Fuji right now', 400),
      voice("I'll check the weather at Mount Fuji.", 600)
    ])

    expect(prompt).toBe('Nice. Can you look up the weather at Mount Fuji right now')
  })

  it('every answered small-talk exchange of a chat stays out of the next request', () => {
    const CHAT: [string, string][] = [
      ['Chi sei?', 'Sono il tuo assistente vocale e sono qui per aiutarti.'],
      ['Ciao, come stai', 'Sto bene, grazie per averlo chiesto.'],
      ['Allora, cos’è un vulcano', 'È una struttura geologica della crosta terrestre.'],
      ['Perche\u0301 il cielo è blu', 'La luce blu si diffonde di più.'],
      ['Cosa significa e-mail', 'Vuol dire posta elettronica in inglese.'],
      ['Qual è la differenza tra TCP e UDP?', 'TCP garantisce la consegna, UDP no.'],
      ['Hai un nome?', 'Sì, il mio nome è Hermes.'],
      ['Sei un assistente?', 'Sì, sono il tuo assistente.'],
      ['Che ore sono', 'Sono le nove del mattino.'],
      ["Hi. Quick one to start. What's the capital of Australia", 'The capital of Australia is Canberra.'],
      ['And about how long does it take to climb it', 'About six hours up and three or four down.'],
      ['Cool. Remind me, what was the height you said, in meters', 'It is 3,776 meters tall.'],
      ['Is that climb okay for a beginner in summer', 'Yes, with care: go slowly on the Yoshida Trail.']
    ]

    for (const [question, answer] of CHAT) {
      const ask = 'Look up the weather in Tokyo right now'
      const { prompt } = delegationPrompt([user(question, 0), voice(answer, 200), user(ask, 400)])

      expect(prompt, `${question} / ${answer}`).toBe(ask)
    }
  })

  const listening = 'Certo, ti ascolto, vai pure.'

  it.each([
    ['Puoi trovare un ristorante', listening],
    ['Potresti prenotare per due?', listening],
    ['Riesci a trovare un tavolo', listening],
    ['Vorresti cercare un ristorante?', listening],
    ['Per favore trova un ristorante', listening],
    ['Ti dispiace prenotare un tavolo?', listening],
    ['Quando puoi prenotare per due?', listening],
    ['Quanto fa due più due e prenota un tavolo da Nopa', 'Due più due fa quattro.'],
    ['Quanto fa due più due e prenota un tavolo?', 'Due più due fa quattro.'],
    ['Che ore sono, aggiungi anche il meteo', 'Sono le nove del mattino.'],
    ['Chi sei poi trova un ristorante', 'Sono il tuo assistente vocale.'],
    ['Chi sei e puoi prenotare un tavolo?', 'Sono il tuo assistente vocale.'],
    ['Sei persone', listening],
    ['È per due', listening],
    ['Quanto costa un volo per Roma?', 'Controllo subito i prezzi per te.'],
    ['Come up with a plan', "Sure, I'm all ears, go ahead."]
  ])('keeps the entire request across a voice reply to "%s"', (request, reply) => {
    const context = [user(request, 0), voice(reply, 200)]

    expect(answeredByVoice(context, context[0])).toBe(false)
    expect(delegationPrompt([...context, user('per domani', 400)]).prompt).toBe(`${request} per domani`)
  })

  it('review R2: a full answer to the question half of an utterance never drops its work half', () => {
    const asked = "What's two plus two, and book a table at Nopa for Friday"
    const { prompt } = delegationPrompt([
      user(asked, 0),
      voice('Two plus two is four, of course.', 200),
      user('And the table', 400)
    ])

    expect(prompt).toBe(`${asked} And the table`)
  })

  it('Greptile: a request phrased as a question keeps its halves across any listening reply', () => {
    for (const reply of ["I'm all ears.", "Sure, I'm all ears, go ahead.", 'Go on.', 'Mm-hmm, I am listening now.']) {
      const context = [user('Can you find a restaurant', 0), voice(reply, 200), user('near the office', 400)]

      expect(delegationPrompt(context).prompt, reply).toBe('Can you find a restaurant near the office')
    }
  })

  it('a promise, an acknowledgement or a question back after an unpunctuated question keeps it in', () => {
    const question = "What's the weather like in Paris"
    const REPLIES = ["I'll check the weather in Paris for you.", 'Let me look that up.', ...ACKNOWLEDGEMENTS_ONLY]

    for (const reply of REPLIES) {
      const context = [user(question, 0), voice(reply, 200), user('and in Rome', 400)]

      expect(delegationPrompt(context).prompt, reply).toBe(`${question} and in Rome`)
    }
  })

  it("consecutive hand-offs each carry only their own question, with Hermes' spoken answers between", () => {
    const QUESTIONS = [
      "Hey, quick question. What's the tallest mountain in Japan",
      'Nice. How tall is it in feet',
      'And about how long does it take to climb it',
      'Cool. Remind me, what was the height you said, in meters'
    ]
    const ANSWERS = ['Mount Fuji.', 'About 12,388 feet.', 'About six hours up.', '3,776 meters.']
    const transcript: LiveTranscriptFragment[] = []
    const requests: string[] = []
    let through: LiveTranscriptFragment | null = null

    QUESTIONS.forEach((question, index) => {
      const at = index * 10_000
      transcript.push(user(question, at), voice('Checking.', at + 500))

      const heard = delegationPrompt(transcript, through)
      requests.push(heard.said)
      through = heard.through
      transcript.push({ ...voice(ANSWERS[index], at + 3_000), relayed: true })
    })

    expect(requests).toEqual(QUESTIONS)
  })

  it('only an answer to a question cuts: acknowledgements and questions back keep the request whole', () => {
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
        for (const ack of ACKNOWLEDGEMENTS_ONLY) {
          const context = [user(question, 0), voice(ack, 200), user(parts[0], 400)]

          expect(delegationPrompt(context).prompt, JSON.stringify(context)).toBe(`${question} ${parts[0]}`)
        }
      }
    }
  })
})
