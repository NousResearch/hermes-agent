// @vitest-environment jsdom
// A fresh draft's spoken lines follow only the chat its own voice submission creates.
import { act, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { beforeEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { $sessionStates } from '@/store/session-states'
import { $voiceSpokenLines, VOICE_SPOKEN_LINES_STORAGE_KEY } from '@/store/voice-spoken-lines'

import { useVoiceSpokenLineBinding } from './use-voice-spoken-line-binding'

const stored = () => JSON.parse(window.localStorage.getItem(VOICE_SPOKEN_LINES_STORAGE_KEY) ?? '{}')

function chatOpened($chat: ReturnType<typeof atom<null | string>>, id: string, prompt: string) {
  $sessionStates.set({
    ...$sessionStates.get(),
    [`rt-${id}`]: {
      ...createClientSessionState(id),
      messages: [{ id: `user-${prompt}`, parts: [{ text: prompt, type: 'text' }], role: 'user' }]
    }
  })
  $chat.set(id)
}

beforeEach(() => {
  window.localStorage.clear()
  $voiceSpokenLines.set({})
  $sessionStates.set({})
})

describe('useVoiceSpokenLineBinding', () => {
  it("files a draft's line in the chat its voice submission creates", async () => {
    const $chat = atom<null | string>(null)
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat))

    result.current.beginSpokenLine()("Sure, I'll get on that.")
    await act(() => result.current.submitFromVoice(() => chatOpened($chat, 'fresh', 's1')))

    expect(Object.keys(stored())).toEqual(['fresh::s1'])
  })

  it('drops a draft line when the user opens another chat instead', async () => {
    const $chat = atom<null | string>(null)
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat))

    result.current.beginSpokenLine()('One moment.')
    act(() => chatOpened($chat, 'older', 's0'))
    act(() => $chat.set(null))
    // A fresh draft again, and the user sends from it by voice: the old line stays dropped.
    await act(async () => {
      await result.current.submitFromVoice(() => chatOpened($chat, 'next', 's2'))
    })

    expect(stored()).toEqual({})
  })

  it("a call that ended in an empty draft leaves nothing for the next call's chat", async () => {
    const $chat = atom<null | string>(null)
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat))

    // Small talk only, then hang up; "New chat" on an empty draft changes nothing.
    result.current.beginSpokenLine()('Hey, what can I do for you?')
    result.current.endSpokenLines()

    // The next call's first request creates the chat.
    result.current.beginSpokenLine()("Sure, I'll check the forecast.")
    await act(() => result.current.submitFromVoice(() => chatOpened($chat, 'second-call', 's1')))

    expect(stored()['second-call::s1'].lines.map((line: { text: string }) => line.text)).toEqual([
      "Sure, I'll check the forecast."
    ])
  })
})
