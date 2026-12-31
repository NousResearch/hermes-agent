// @vitest-environment jsdom
// The chat a voice call creates is named after the user's first words and marked a voice chat.
import { describe, expect, it, vi } from 'vitest'

import { setNewSessionTitle } from '@/store/new-session-title'

import { applyNewSessionTitle, voiceChatTitle } from './new-session-title'

describe('voice chat title', () => {
  it("names the chat after the user's first words, one line, cut at a word", () => {
    expect(voiceChatTitle("  Hey, quick question.\n What's the tallest mountain in Japan  ")).toBe(
      "Hey, quick question. What's the tallest mountain in Japan"
    )
    expect(voiceChatTitle('So I was wondering whether you could tell me everything about the history of owls')).toBe(
      'So I was wondering whether you could tell me everything…'
    )
  })

  it("sets it as a voice chat's title, so the backend persists and lists the chat", async () => {
    const requestGateway = vi.fn(async () => ({ title: 'Tell me about owls' }))

    await applyNewSessionTitle('rt-1', 'stored-1', null, requestGateway as never, 'Tell me about owls')

    expect(requestGateway).toHaveBeenCalledWith('session.title', {
      session_id: 'rt-1',
      title: 'Tell me about owls',
      voice_chat: true
    })
  })

  it('keeps a /new name the user chose: set as theirs first, then the voice chat flag', async () => {
    const requestGateway = vi.fn(async (_method: string, params: { title: string }) => ({ title: params.title }))
    setNewSessionTitle('My owl notes')

    await applyNewSessionTitle('rt-1', 'stored-1', null, requestGateway as never, 'Tell me about owls')

    expect(requestGateway.mock.calls.map(call => call[1])).toEqual([
      { session_id: 'rt-1', title: 'My owl notes' },
      { session_id: 'rt-1', title: 'My owl notes', voice_chat: true }
    ])
  })

  it('still marks and names the voice chat when the /new name is refused', async () => {
    const requestGateway = vi.fn(async (_method: string, params: { title: string; voice_chat?: true }) => {
      if (!params.voice_chat) {
        throw new Error("Title 'Taken name' is already in use by session other")
      }

      return { title: params.title }
    })
    setNewSessionTitle('Taken name')

    await applyNewSessionTitle('rt-1', 'stored-1', null, requestGateway as never, 'Tell me about owls')

    expect(requestGateway.mock.calls.map(call => call[1])).toEqual([
      { session_id: 'rt-1', title: 'Taken name' },
      { session_id: 'rt-1', title: 'Tell me about owls', voice_chat: true }
    ])
  })

  it('leaves a chat a request created alone', async () => {
    const requestGateway = vi.fn()

    await applyNewSessionTitle('rt-1', 'stored-1', null, requestGateway as never)

    expect(requestGateway).not.toHaveBeenCalled()
  })
})
