// A live call's captions: the voice's own lines, never the answer it reads out, and the user's
// words it answered itself shown as "You said" right before that answer.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { LiveVoiceCaptions } from './live-voice-captions'

const ANSWER = 'The tests are fixed and all three pass now. Discount percentages were used as multipliers.'

function call() {
  const filed: Array<[string, string | undefined]> = []
  let speaking = false

  const captions = new LiveVoiceCaptions({
    begin: () => (text, speaker) => filed.push([text, speaker]),
    isSpeaking: () => speaking,
    shown: () => [ANSWER]
  })

  return { captions, filed, setSpeaking: (value: boolean) => (speaking = value) }
}

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('live voice captions', () => {
  it("shows the user's question no Hermes turn took, then the voice's answer to it, even when it restates the result", () => {
    const { captions, filed } = call()

    captions.handOff()
    captions.voiceSaid('The tests are fixed and all three pass now.')
    vi.advanceTimersByTime(2_000)
    expect(filed).toEqual([])

    captions.userSaid('What have you ')
    captions.userSaid('found so far?')
    vi.advanceTimersByTime(1_500)
    captions.voiceSaid("That's done: the tests are fixed and all three pass now.")
    vi.advanceTimersByTime(5_000)

    expect(filed).toEqual([
      ['What have you found so far?', 'user'],
      ["That's done: the tests are fixed and all three pass now.", undefined]
    ])
  })

  it('a request a Hermes turn took shows as its prompt row, not as "You said"; the acknowledgement still shows', () => {
    const { captions, filed } = call()

    captions.userSaid('Fix the failing test in the bike shop project.')
    vi.advanceTimersByTime(1_300)
    captions.voiceSaid("Sure, I'll get on that.")
    captions.delegated()
    vi.advanceTimersByTime(6_000)

    expect(filed).toEqual([["Sure, I'll get on that.", undefined]])
  })

  it('a request said in two breaths is one prompt row: neither half shows as "You said"', () => {
    const { captions, filed } = call()

    captions.userSaid('In the bike shop project, one of the tests is failing.')
    vi.advanceTimersByTime(1_300)
    captions.voiceSaid('Okay.')
    vi.advanceTimersByTime(1_300)
    captions.userSaid('Can you figure out why and fix it?')
    vi.advanceTimersByTime(1_000)
    captions.delegated()
    captions.voiceSaid('On it!')
    vi.advanceTimersByTime(6_000)

    expect(filed).toEqual([
      ['Okay.', undefined],
      ['On it!', undefined]
    ])
  })

  it('words nobody answers still show once they settle', () => {
    const { captions, filed } = call()

    captions.userSaid('Hmm, okay.')
    vi.advanceTimersByTime(17_000)

    expect(filed).toEqual([['Hmm, okay.', 'user']])
  })

  it('empty user deltas and later hand-offs of the same answer never cut a line into words', () => {
    const { captions, filed, setSpeaking } = call()

    setSpeaking(true)
    captions.voiceSaid('Still on it, ')
    captions.userSaid('')
    captions.voiceSaid('looking through the project now.')
    setSpeaking(false)
    vi.advanceTimersByTime(1_300)
    expect(filed).toEqual([['Still on it, looking through the project now.', undefined]])

    // The answer streams in: handed over sentence by sentence while the voice reads it.
    captions.handOff()
    captions.voiceSaid('The tests ')
    captions.handOff()
    captions.voiceSaid('are fixed and all three pass now. ')
    captions.handOff()
    captions.voiceSaid('Discount percentages were used as multipliers.')
    vi.advanceTimersByTime(2_000)

    expect(filed).toEqual([['Still on it, looking through the project now.', undefined]])
  })

  it('a slow reply still answers the question, and a slow delegation still takes the request', () => {
    const { captions, filed } = call()

    captions.handOff()
    captions.voiceSaid('The tests are fixed and all three pass now.')
    vi.advanceTimersByTime(2_000)

    captions.userSaid('What have you found so far?')
    vi.advanceTimersByTime(6_000)
    captions.voiceSaid('The tests are fixed and all three pass now.')
    vi.advanceTimersByTime(4_000)
    expect(filed).toEqual([
      ['What have you found so far?', 'user'],
      ['The tests are fixed and all three pass now.', undefined]
    ])

    captions.userSaid('Now add a test for a zero discount.')
    vi.advanceTimersByTime(7_000)
    captions.delegated()
    vi.advanceTimersByTime(20_000)
    expect(filed).toHaveLength(2)
  })
})
