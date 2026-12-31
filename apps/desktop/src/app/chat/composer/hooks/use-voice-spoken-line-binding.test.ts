// @vitest-environment jsdom
// A fresh draft's spoken lines follow only the chat its own voice submission creates.
import { act, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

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

/** The chat a call's first exchange creates: a session with no prompt, no message at all. */
function voiceChatOpened($chat: ReturnType<typeof atom<null | string>>, id: string) {
  $sessionStates.set({ ...$sessionStates.get(), [`rt-${id}`]: createClientSessionState(id) })
  $chat.set(id)

  return `rt-${id}`
}

const linesOf = (key: string) =>
  (stored()[key]?.lines ?? []).map((line: { speaker?: string; text: string }) =>
    line.speaker ? `${line.speaker}: ${line.text}` : line.text
  )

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

describe('a call the voice answers itself', () => {
  it("creates its chat on the first exchange, and shows the call's lines there as they are said", async () => {
    const $chat = atom<null | string>(null)
    const startChat = vi.fn(async () => voiceChatOpened($chat, 'talk'))
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, startChat))

    // The voice greets; no chat for that alone.
    result.current.beginSpokenLine()('Hey! What can I do for you?')
    expect(startChat).not.toHaveBeenCalled()

    // The first exchange: the user's words the voice answered, then its reply.
    const heard = result.current.beginSpokenLine()
    const reply = result.current.beginSpokenLine()
    await act(async () => {
      heard('Tell me a fun fact about owls.', 'user')
      reply('Owls can turn their heads about 270 degrees.')
    })

    expect(startChat).toHaveBeenCalledTimes(1)
    expect(startChat).toHaveBeenCalledWith('Tell me a fun fact about owls.')

    // The next exchange goes straight into that chat, after the first.
    await act(async () => {
      result.current.beginSpokenLine()('Another one, please.', 'user')
      result.current.beginSpokenLine()('A group of owls is called a parliament.')
    })

    expect(startChat).toHaveBeenCalledTimes(1)
    expect(linesOf('talk::voice-call')).toEqual([
      'Hey! What can I do for you?',
      'user: Tell me a fun fact about owls.',
      'Owls can turn their heads about 270 degrees.',
      'user: Another one, please.',
      'A group of owls is called a parliament.'
    ])
  })

  it('keeps its lines in the chat after the call ends, even when the chat landed as it ended', async () => {
    const $chat = atom<null | string>(null)
    let open: () => void = () => undefined
    const startChat = vi.fn(
      () => new Promise<string>(resolve => (open = () => resolve(voiceChatOpened($chat, 'late'))))
    )
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, startChat))

    result.current.beginSpokenLine()('What time is it in Tokyo?', 'user')
    result.current.beginSpokenLine()("It's about 3 PM there.")
    // Hang up while the chat is being created.
    result.current.endSpokenLines()
    await act(async () => open())

    expect(linesOf('late::voice-call')).toEqual(['user: What time is it in Tokyo?', "It's about 3 PM there."])
  })

  it('a request made later continues that chat instead of creating a second one', async () => {
    const $chat = atom<null | string>(null)
    let open: () => void = () => undefined
    const startChat = vi.fn(() => new Promise<string>(resolve => (open = () => resolve(voiceChatOpened($chat, 'one')))))
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, startChat))

    result.current.beginSpokenLine()('Hi there.', 'user')
    result.current.beginSpokenLine()('Hi! How can I help?')

    // The voice hands the next request to Hermes while the chat is still being created.
    const chatAtSubmit: Array<null | string> = []
    const handOff = result.current.submitFromVoice(() => {
      chatAtSubmit.push($chat.get())
      chatOpened($chat, 'one', 's1')
    })
    await act(async () => {
      open()
      await handOff
    })
    result.current.beginSpokenLine()("Sure, I'll look that up.")

    expect(startChat).toHaveBeenCalledTimes(1)
    // The request went into the chat the call made, which existed by then.
    expect(chatAtSubmit).toEqual(['one'])
    expect(linesOf('one::voice-call')).toEqual(['user: Hi there.', 'Hi! How can I help?'])
    expect(linesOf('one::s1')).toEqual(["Sure, I'll look that up."])
  })

  it("a request waiting for the call's chat is dropped when the user opened another chat meanwhile", async () => {
    const $chat = atom<null | string>(null)
    let settle: (created: null | string) => void = () => undefined
    const startChat = vi.fn(() => new Promise<null | string>(resolve => (settle = resolve)))
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, startChat))

    result.current.beginSpokenLine()('Hi there.', 'user')
    const submit = vi.fn()
    const handOff = result.current.submitFromVoice(submit)
    // The user opens chat B; the create sees the move and makes no chat.
    act(() => chatOpened($chat, 'chat-b', 'b1'))
    await act(async () => {
      settle(null)
      await handOff
    })

    expect(submit).not.toHaveBeenCalled()
    expect(stored()).toEqual({})
  })

  it("an ended call's lines are dropped when its chat could not be created, never filed in the next call's", async () => {
    const $chat = atom<null | string>(null)
    let fail: () => void = () => undefined
    const startChat = vi
      .fn<(said: string) => Promise<null | string>>()
      .mockImplementationOnce(() => new Promise((_, reject) => (fail = () => reject(new Error('down')))))
      .mockImplementationOnce(async () => voiceChatOpened($chat, 'second'))
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, startChat))

    result.current.beginSpokenLine()('First call words.', 'user')
    result.current.endSpokenLines()
    await act(async () => fail())

    await act(async () => result.current.beginSpokenLine()('Second call words.', 'user'))

    expect(linesOf('second::voice-call')).toEqual(['user: Second call words.'])
  })

  it("never writes the call's lines into the chat's messages", async () => {
    const $chat = atom<null | string>(null)
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, async () => voiceChatOpened($chat, 'quiet')))

    await act(async () => {
      result.current.beginSpokenLine()('How are you?', 'user')
      result.current.beginSpokenLine()("I'm great, thanks for asking!")
    })
    result.current.endSpokenLines()

    // Display rows only: the session the model reads has no message, the lines live in their store.
    expect($sessionStates.get()['rt-quiet']?.messages).toEqual([])
    expect(linesOf('quiet::voice-call')).toEqual(['user: How are you?', "I'm great, thanks for asking!"])
  })

  it('a chat that could not be created is asked for again by the next exchange', async () => {
    const $chat = atom<null | string>(null)
    const startChat = vi
      .fn<(said: string) => Promise<null | string>>()
      .mockResolvedValueOnce(null)
      .mockImplementationOnce(async () => voiceChatOpened($chat, 'retry'))
    const { result } = renderHook(() => useVoiceSpokenLineBinding($chat, startChat))

    await act(async () => result.current.beginSpokenLine()('First try.', 'user'))
    await act(async () => result.current.beginSpokenLine()('Second try.', 'user'))

    expect(startChat).toHaveBeenCalledTimes(2)
    expect(linesOf('retry::voice-call')).toEqual(['user: First try.', 'user: Second try.'])
  })
})
