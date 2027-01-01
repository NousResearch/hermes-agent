// The caller's live words on a call: shown while they speak, gone in the same tick the chat takes
// them ("You said" caption or the hand-off's prompt row), so the words never show twice.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LiveTranscriptFragment } from '@/lib/voice-live'

import { createLiveMicFeed } from './live-mic-feed'
import { LiveVoiceCaptions } from './live-voice-captions'

function call() {
  const filed: Array<[string, string | undefined]> = []
  const feed = createLiveMicFeed(() => null)
  // At the moment each caption lands, what the live line still shows.
  const interimAtFile: string[] = []
  let speaking = false

  const captions = new LiveVoiceCaptions({
    begin: () => (text, speaker) => {
      interimAtFile.push(feed.words.get())
      filed.push([text, speaker])
    },
    isSpeaking: () => speaking,
    onInterim: text => feed.words.set(text)
  })

  return {
    captions,
    feed,
    filed,
    interimAtFile,
    setSpeaking: (value: boolean) => (speaking = value)
  }
}

const fragment =
  (speaker: LiveTranscriptFragment['speaker']) =>
  (text: string, startMs = 0, extra: Partial<LiveTranscriptFragment> = {}): LiveTranscriptFragment => ({
    endMs: startMs,
    speaker,
    startMs,
    text,
    ...extra
  })

const user = fragment('user')
const voice = fragment('assistant')

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('live call words', () => {
  it('grow as the caller speaks and are replaced by the "You said" caption, never shown beside it', () => {
    const { captions, feed, filed, interimAtFile } = call()

    captions.userSaid(user('Hey there, ', 0))
    expect(feed.words.get()).toBe('Hey there,')
    captions.userSaid(user('how is it going?', 400))
    expect(feed.words.get()).toBe('Hey there, how is it going?')

    // The utterance settles but waits for the voice's reply: the words stay until it is filed.
    vi.advanceTimersByTime(1_700)
    expect(feed.words.get()).toBe('Hey there, how is it going?')

    captions.voiceSaid(voice('Going great, thanks!', 2_000))
    vi.advanceTimersByTime(5_000)

    expect(filed).toEqual([
      ['Hey there, how is it going?', 'user'],
      ['Going great, thanks!', undefined]
    ])
    expect(interimAtFile[0]).toBe('')
    expect(feed.words.get()).toBe('')
  })

  it('a hand-off takes the words: they leave the live line with no caption', () => {
    const { captions, feed, filed } = call()

    captions.userSaid(user('Check the weather in Lisbon please.'))
    expect(feed.words.get()).toBe('Check the weather in Lisbon please.')
    captions.delegated()

    expect(feed.words.get()).toBe('')
    vi.advanceTimersByTime(20_000)
    expect(filed).toEqual([])
  })

  it("shows the vendor's running hypothesis, replaced (not appended) by each update and by the transcript", () => {
    const { captions, feed } = call()

    captions.userHearing('Hello')
    captions.userHearing('Hello, my name is')
    expect(feed.words.get()).toBe('Hello, my name is')

    captions.userSaid(user('Hello, my name is Sam. ', 0, { item: 'item_1' }))
    expect(feed.words.get()).toBe('Hello, my name is Sam.')

    captions.userHearing('And I')
    expect(feed.words.get()).toBe('Hello, my name is Sam. And I')
  })

  it('a new utterance while the last one waits for its reply keeps both until each is filed', () => {
    const { captions, feed } = call()

    captions.userSaid(user('First thing. ', 0, { utterance: 1 }))
    captions.userSaid(user('Second thing.', 2_000, { utterance: 2 }))

    expect(feed.words.get()).toBe('First thing. Second thing.')
  })

  it('ending the call files what was said and blanks the live line and the level', () => {
    const { captions, feed, filed } = call()
    feed.attach({} as MediaStream)

    captions.userSaid(user('Half a sentence'))
    captions.flush()
    feed.reset()

    expect(filed).toEqual([['Half a sentence', 'user']])
    expect(feed.words.get()).toBe('')
    expect(feed.level.get()).toBe(0)
  })

  it("a restarted call shows its first words even when they repeat the last call's hypothesis", () => {
    const { captions, feed } = call()

    // Grok's live hypothesis, then the call ends before it becomes a transcript.
    captions.userHearing('Hello')
    captions.flush()
    feed.reset()

    captions.userHearing('Hello')

    expect(feed.words.get()).toBe('Hello')
  })

  it('dispose (unmount mid-call) blanks the live line', () => {
    const { captions, feed } = call()

    captions.userSaid(user('Going away now'))
    captions.dispose()

    expect(feed.words.get()).toBe('')
  })
})

describe('live mic feed', () => {
  it('reads one capture at a time and stops the reading on reset', () => {
    const closed: number[] = []
    let id = 0
    let push: (level: number) => void = () => undefined

    const feed = createLiveMicFeed((_stream, onLevel) => {
      const mine = ++id
      push = onLevel

      return { close: () => closed.push(mine) }
    })

    feed.attach({} as MediaStream)
    push(0.7)
    expect(feed.level.get()).toBe(0.7)

    // A reconnect hands a new capture: the old reading stops first.
    feed.attach({} as MediaStream)
    expect(closed).toEqual([1])

    feed.reset()
    expect(closed).toEqual([1, 2])
    expect(feed.level.get()).toBe(0)
  })
})
