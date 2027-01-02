// A live call's captions: the voice's own lines, never what it reads out for Hermes, and the user's
// words it answered itself shown as "You said" right before that answer.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LiveTranscriptFragment } from '@/lib/voice-live'

import { LiveVoiceCaptions } from './live-voice-captions'

function call() {
  const filed: Array<[string, string | undefined]> = []
  let speaking = false

  const captions = new LiveVoiceCaptions({
    begin: () => (text, speaker) => filed.push([text, speaker]),
    isSpeaking: () => speaking
  })

  return { captions, filed, setSpeaking: (value: boolean) => (speaking = value) }
}

const voice = (text: string, startMs = 0, extra: Partial<LiveTranscriptFragment> = {}): LiveTranscriptFragment => ({
  endMs: startMs,
  speaker: 'assistant',
  startMs,
  text,
  ...extra
})

const user = (text: string, startMs = 0, extra: Partial<LiveTranscriptFragment> = {}): LiveTranscriptFragment => ({
  endMs: startMs,
  speaker: 'user',
  startMs,
  text,
  ...extra
})

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('live voice captions', () => {
  it("shows the user's question no Hermes turn took, then the voice's answer to it, even when it restates the result", () => {
    const { captions, filed } = call()

    captions.voiceSaid(voice('The tests are fixed and all three pass now.', 0, { relayed: true }))
    vi.advanceTimersByTime(2_000)
    expect(filed).toEqual([])

    captions.userSaid(user('What have you ', 3_000))
    captions.userSaid(user('found so far?', 3_400))
    vi.advanceTimersByTime(1_700)
    captions.voiceSaid(voice("That's done: the tests are fixed and all three pass now.", 5_500))
    vi.advanceTimersByTime(5_000)

    expect(filed).toEqual([
      ['What have you found so far?', 'user'],
      ["That's done: the tests are fixed and all three pass now.", undefined]
    ])
  })

  it('a request a Hermes turn took shows as its prompt row, not as "You said"; the acknowledgement still shows', () => {
    const { captions, filed } = call()

    captions.userSaid(user('Fix the failing test in the bike shop project.'))
    vi.advanceTimersByTime(1_000)
    captions.voiceSaid(voice("Sure, I'll get on that.", 1_000))
    captions.delegated()
    vi.advanceTimersByTime(6_000)

    expect(filed).toEqual([["Sure, I'll get on that.", undefined]])
  })

  it('words nobody answers still show once they settle', () => {
    const { captions, filed } = call()

    captions.userSaid(user('Hmm, okay.'))
    vi.advanceTimersByTime(17_000)

    expect(filed).toEqual([['Hmm, okay.', 'user']])
  })

  it('a hand-off mid-sentence lets the voice finish its own sentence, and the reading is never filed', () => {
    const { captions, filed, setSpeaking } = call()

    setSpeaking(true)
    captions.voiceSaid(voice("I'm still "))
    captions.voiceSaid(voice('on it. The tests ', 0, { relayed: true }))
    captions.voiceSaid(voice('are fixed and all three pass now.', 0, { relayed: true }))
    setSpeaking(false)
    vi.advanceTimersByTime(2_000)

    expect(filed).toEqual([["I'm still on it.", undefined]])
  })

  it("each of a vendor's reply items is its own line, and a cut-off one keeps only the words heard", () => {
    const { captions, filed } = call()

    captions.voiceSaid(voice('On it, checking the forecast.', 0, { item: 'item_1' }))
    captions.voiceSaid(voice('Saturday has the better hiking conditions: sunny and dry.', 0, { item: 'item_2' }))
    captions.voiceCut('item_2', 'Saturday has the better')
    vi.advanceTimersByTime(2_000)

    expect(filed).toEqual([
      ['On it, checking the forecast.', undefined],
      ['Saturday has the better', undefined]
    ])
  })

  it('the user\'s words transcribed after the reply began still show before that reply', () => {
    const { captions, filed } = call()

    // Grok: the reply starts as the user stops; their transcript (stamped when they began) lands later.
    captions.voiceSaid(voice('Still on it, gathering trail details.', 2_000, { item: 'item_9' }))
    captions.userSaid(user('How far along are you? ', 1_000, { item: 'item_8' }))
    vi.advanceTimersByTime(5_000)

    expect(filed).toEqual([
      ['How far along are you?', 'user'],
      ['Still on it, gathering trail details.', undefined]
    ])
  })

  it("an interjection the voice made while the user talked on is no part of its reply", () => {
    const { captions, filed, setSpeaking } = call()

    setSpeaking(true)
    captions.userSaid(user('Check the forecast and find three trails. ', 0, { utterance: 1 }))
    captions.voiceSaid(voice('Mm-hm. ', 4_000))
    captions.userSaid(user('And save it to a file called hike plan.', 4_300, { utterance: 1 }))
    captions.delegated()
    captions.voiceSaid(voice("I'll compare the weekend weather and save the trails.", 6_000))
    setSpeaking(false)
    vi.advanceTimersByTime(3_000)

    expect(filed).toEqual([["I'll compare the weekend weather and save the trails.", undefined]])

    // Words it is in the middle of while the user goes on are its reply, not an interjection.
    filed.length = 0
    captions.voiceSaid(voice("I'll check ", 20_000))
    captions.userSaid(user('and save it to a file.', 20_200, { utterance: 3 }))
    captions.voiceSaid(voice('the weekend forecast.', 20_600))
    vi.advanceTimersByTime(20_000)

    expect(filed).toEqual([
      ["I'll check the weekend forecast.", undefined],
      ['and save it to a file.', 'user']
    ])
  })

  it("a short reply to words the user had finished stays when they ask the next thing", () => {
    const { captions, filed } = call()

    captions.userSaid(user('Is Saturday sunny?', 0, { utterance: 1 }))
    vi.advanceTimersByTime(1_700)
    captions.voiceSaid(voice('Yes.', 2_000))
    captions.userSaid(user('And Sunday?', 2_500, { utterance: 2 }))
    vi.advanceTimersByTime(20_000)

    expect(filed).toEqual([
      ['Is Saturday sunny?', 'user'],
      ['Yes.', undefined],
      ['And Sunday?', 'user']
    ])
  })

  it('its own answer right after a reading the user talked over is a caption', () => {
    const { captions, filed } = call()

    captions.voiceSaid(voice('Saturday is the better day, ', 0, { endMs: 1_500, relayed: true }))
    captions.userSaid(user('Wait, is it windy?', 1_600, { endMs: 2_400, utterance: 4 }))
    vi.advanceTimersByTime(900)
    captions.voiceSaid(voice('A little, light wind only.', 2_900, { endMs: 4_000 }))
    vi.advanceTimersByTime(20_000)

    expect(filed).toEqual([
      ['Wait, is it windy?', 'user'],
      ['A little, light wind only.', undefined]
    ])
  })

  it('a reply still playing behind the next one keeps only what was heard when cut', () => {
    const { captions, filed, setSpeaking } = call()

    setSpeaking(true)
    captions.voiceSaid(voice('For a sunny day I would bring layers and plenty of water.', 0, { item: 'item_a' }))
    // The next reply's transcript arrives while the first one still plays.
    captions.voiceSaid(voice('Also sunscreen.', 0, { item: 'item_b' }))
    captions.voiceCut('item_a', 'For a sunny day I would bring')
    captions.voiceCut('item_b', '')
    setSpeaking(false)
    vi.advanceTimersByTime(3_000)

    expect(filed).toEqual([['For a sunny day I would bring', undefined]])
  })

  it('a voice line still open is never filed after words said later', () => {
    const { captions, filed, setSpeaking } = call()

    setSpeaking(true)
    captions.voiceSaid(voice('Here is a long rundown of every trail, ', 0))
    captions.userSaid(user('Mhm, go on.', 1_000, { utterance: 7 }))

    for (let second = 1; second <= 18; second += 1) {
      vi.advanceTimersByTime(1_000)
      captions.voiceSaid(voice('and more. ', second * 1_000))
    }

    setSpeaking(false)
    vi.advanceTimersByTime(20_000)

    expect(filed.map(([text]) => text.slice(0, 22))).toEqual(['Here is a long rundown', 'Mhm, go on.'])
  })
})
