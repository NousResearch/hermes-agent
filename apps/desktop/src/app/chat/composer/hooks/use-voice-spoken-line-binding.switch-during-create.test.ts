// @vitest-environment jsdom
// Review of #168914: the user opens chat B after the call's chat was shown but before its create
// returned (the title write is still in flight). The create still resolves to its runtime id.
import { act, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { beforeEach, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { $sessionStates } from '@/store/session-states'
import { $voiceSpokenLines, VOICE_SPOKEN_LINES_STORAGE_KEY } from '@/store/voice-spoken-lines'

import { useVoiceSpokenLineBinding } from './use-voice-spoken-line-binding'

const stored = () => JSON.parse(window.localStorage.getItem(VOICE_SPOKEN_LINES_STORAGE_KEY) ?? '{}')

beforeEach(() => {
  window.localStorage.clear()
  $voiceSpokenLines.set({})
  $sessionStates.set({})
})

it("a switch to chat B during the create's title write keeps the call's lines and request out of B", async () => {
  const $chat = atom<null | string>(null)
  let finish: () => void = () => undefined
  const startChat = vi.fn(
    () =>
      new Promise<string>(resolve => {
        // create returned: the new chat is on screen, then the title RPC runs
        $sessionStates.set({ ...$sessionStates.get(), 'rt-voice': createClientSessionState('voice') })
        $chat.set('voice')
        finish = () => resolve('rt-voice')
      })
  )
  const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, startChat))

  result.current.beginSpokenLine()('Private question for the voice.', 'user')
  result.current.beginSpokenLine()('Private answer.')
  const submit = vi.fn(() => undefined)
  const handOff = result.current.submitFromVoice(submit)

  // user clicks chat B in the sidebar while the title write is in flight
  act(() => {
    $sessionStates.set({ ...$sessionStates.get(), 'rt-b': createClientSessionState('chat-b') })
    $chat.set('chat-b')
  })
  await act(async () => {
    finish()
    await handOff
  })

  expect(Object.keys(stored()).some(k => k.startsWith('chat-b'))).toBe(false)
  expect(submit).not.toHaveBeenCalled()
})

it('a request waiting for a create that made no chat stays out of another draft the user came back to', async () => {
  const $chat = atom<null | string>(null)
  let finish: () => void = () => undefined
  const startChat = vi.fn(() => new Promise<null>(resolve => (finish = () => resolve(null))))
  const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, startChat))

  result.current.beginSpokenLine()('Book me a table for two.', 'user')
  const submit = vi.fn(() => undefined)
  const handOff = result.current.submitFromVoice(submit)

  // The user opens chat B, then starts a new blank draft; the create then makes no chat.
  act(() => {
    $sessionStates.set({ ...$sessionStates.get(), 'rt-b': createClientSessionState('chat-b') })
    $chat.set('chat-b')
  })
  act(() => $chat.set(null))
  await act(async () => {
    finish()
    await handOff
  })

  expect(submit).not.toHaveBeenCalled()
  // Nor do the first draft's lines follow into the new one.
  result.current.beginSpokenLine()('Hello again.', 'user')
  expect(stored()).toEqual({})
})
