import { act, cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { assistantTextPart, type ChatMessage, toChatMessages } from '@/lib/chat-messages'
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

let $messages = atom<ChatMessage[]>([])
const wait = (ms: number) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)))
const spoken = () => playback.calls.map(text => text.trim())

const show = async (messages: ChatMessage[], settleMs = 10_000) => {
  act(() => $messages.set(messages))
  await wait(settleMs)
}

// Each test has its own session and its own words: the in-memory ledger is shared, as it is in one app run.
const openWindow = (sessionId: string, messages: ChatMessage[] = []) => {
  cleanup()
  $messages = atom<ChatMessage[]>(messages)
  const scope = { ...MAIN_COMPOSER_SCOPE, $messages }

  renderHook(() => useAutoSpeakReplies({ conversationActive: false, sessionId }), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <ComposerScopeProvider value={scope}>{children}</ComposerScopeProvider>
    )
  })
}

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

const storedTurn = (id: number, turn: string, answer: string) =>
  toChatMessages([
    {
      id,
      role: 'user',
      content: 'Check it',
      display_metadata: JSON.stringify({ submission_id: turn }),
      message_uid: `prompt-${turn}`
    },
    { id: id + 1, role: 'assistant', content: answer, message_uid: `reply-${turn}` }
  ])

// #175373: an in-place compaction reinserts the retained tail under fresh row ids.
it.each([
  ['after an idle hour', 'Fourteen swans crossed the reservoir at dawn.'],
  ['during playback', 'The violin case was left on the night train.']
])('does not repeat the last reply when compacted %s', async (timing, answer) => {
  const during = timing === 'during playback'
  const base = during ? 2000 : 1000
  const first = storedTurn(base + 1, `first-${base}`, `Opening remark ${base} about river tides.`)
  openWindow(`compacted-${base}`, first)
  await wait(10_000)
  playback.calls.length = 0

  const tail = storedTurn(base + 7, `kept-${base}`, answer)

  if (during) {
    // A streamed reply can be spoken before the first history refresh assigns its uid.
    const part = { ...assistantTextPart(answer), sourceRowId: base + 11 }
    tail[1] = { id: 'assistant-stream-1', role: 'assistant', parts: [part] }
  }

  await show([...first, ...tail], during ? CLIP_MS / 2 : 60 * 60_000)
  expect(spoken()).toEqual([answer])

  const compacted = storedTurn(base + 10, `kept-${base}`, answer)
  await show(compacted)
  expect(spoken()).toEqual([answer])

  // A later answer can have exactly the same words.
  await show([...compacted, ...storedTurn(base + 12, `another-${base}`, answer)])
  expect(spoken()).toEqual([answer, answer])
})
