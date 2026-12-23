// The same chat in two panes of one window (split zones), and a pane that remounts while its reply is
// being read: every clip is read once.

import { act, cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import { clearHeldTurnForTests } from '@/lib/speech-delivery/sink'
import type * as VoicePlayback from '@/lib/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useAutoSpeakReplies } from './use-auto-speak-replies'

const CLIP_MS = 1_000
const playback = vi.hoisted(() => ({ calls: [] as string[] }))

vi.mock('@/lib/voice-playback', async importOriginal => ({
  ...(await importOriginal<typeof VoicePlayback>()),
  playSpeechText: vi.fn(async (text: string) => {
    playback.calls.push(text)
    await new Promise(resolve => setTimeout(resolve, CLIP_MS))

    return true
  }),
  prefetchSpeechSpan: vi.fn()
}))

// Different words in each test: the in-memory ledger is shared, and it would skip text it has heard.
const TWO_PANES = [
  'Amber light came through the kitchen window just after six in the morning.',
  'Two birch trees fell across the road during the storm on Tuesday night.',
  'She keeps her winter jerseys in a cedar chest at the top of the stairs.'
]

const REMOUNT = [
  'Dahlia bulbs should be lifted from the bed before the first hard frost.',
  'Chop the fennel finely and fry it with garlic until it starts to brown.',
  'My ginger cat has learned how to open the fridge with one front paw.'
]

let row = 5_000

const turn = (paragraphs: string[]): ChatMessage[] => {
  row += 1

  return [
    { id: `u${row}`, role: 'user', rowId: row, parts: [{ type: 'text', text: 'Read this.' }] },
    { id: `a${row}`, role: 'assistant', parts: [{ type: 'text', text: paragraphs.join('\n\n') }] }
  ] as ChatMessage[]
}

const showPane = ($messages: ReturnType<typeof atom<ChatMessage[]>>) =>
  renderHook(() => useAutoSpeakReplies({ conversationActive: false, sessionId: 'shared' }), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages }}>{children}</ComposerScopeProvider>
    )
  })

const wait = (ms: number) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)))
const timesRead = (paragraphs: string[]) =>
  paragraphs.map(paragraph => playback.calls.join('\n').split(paragraph).length - 1)

describe('one chat, more than one pane', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    $autoSpeakReplies.set(true)
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    clearHeldTurnForTests()
    $autoSpeakReplies.set(false)
    playback.calls.length = 0
  })

  it('two visible panes read a reply once between them', async () => {
    const $messages = atom<ChatMessage[]>([])

    showPane($messages)
    showPane($messages)
    act(() => $messages.set(turn(TWO_PANES)))
    await wait(30_000)

    expect(timesRead(TWO_PANES)).toEqual([1, 1, 1])
  })

  it('a pane that remounts mid-reply does not read a clip again', async () => {
    const $messages = atom<ChatMessage[]>([])
    const first = showPane($messages)

    act(() => $messages.set(turn(REMOUNT)))
    await wait(CLIP_MS / 2)
    first.unmount()
    showPane($messages)
    await wait(30_000)

    expect(timesRead(REMOUNT)).toEqual([1, 1, 1])
  })
})
