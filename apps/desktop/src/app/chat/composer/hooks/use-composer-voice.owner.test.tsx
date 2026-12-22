// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { useComposerVoice } from './use-composer-voice'

const spies = vi.hoisted(() => ({ lease: vi.fn(async () => undefined), resume: vi.fn(async () => undefined) }))
// A release of this window's conversation lease (its owner argument is the call's agent, if any).
const warmVoiceReleased = () => spies.lease.mock.calls.some(call => (call as unknown[])[1] === false)
const handle = vi.hoisted(() => ({ cancel: vi.fn(), recording: false, start: vi.fn(), stop: vi.fn() }))

vi.mock('./use-mic-recorder', () => ({ useMicRecorder: () => ({ handle, recording: handle.recording }) }))
vi.mock('./use-voice-conversation', () => ({ useVoiceConversation: () => ({ end: vi.fn(), status: 'idle' }) }))
vi.mock('./use-voice-live-conversation', () => ({ useVoiceLiveConversation: () => ({ end: vi.fn(), status: 'idle' }) }))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: vi.fn(async () => undefined) }))
vi.mock('@/lib/tts-lease', async importOriginal => ({
  ...(await importOriginal<object>()),
  syncTtsLease: spies.lease
}))
vi.mock('@/store/wake-word', async importOriginal => ({
  ...(await importOriginal<object>()),
  pauseWakeWord: vi.fn(async () => undefined),
  resumeWakeAfterVoice: spies.resume
}))

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

const composer = (chat: string) =>
  renderHook(
    () =>
      useComposerVoice({
        busy: false,
        clearDraft: vi.fn(),
        disabled: false,
        focusInput: vi.fn(),
        insertText: vi.fn(),
        onSubmit: vi.fn(async () => true),
        onTranscribeAudio: async () => 'words',
        sessionId: chat,
        sessionKey: chat,
        target: `tile:${chat}`
      }),
    { wrapper }
  )

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  handle.stop.mockReset()
})

describe('one voice conversation at a time (#140954)', () => {
  it('moves voice across chats without releasing the wake word or warm voice from under the new owner', async () => {
    const chats = [composer('a'), composer('b'), composer('c')]

    for (const next of [0, 1, 2, 0]) {
      vi.clearAllMocks()
      await act(async () => chats[next]!.result.current.startConversation())
      expect(chats.map(chat => chat.result.current.voiceConversationActive)).toEqual(chats.map((_, i) => i === next))
      expect(spies.resume).not.toHaveBeenCalled()
      expect(warmVoiceReleased()).toBe(false)
    }

    await act(async () => chats[0]!.result.current.endConversation())
    expect(spies.resume).toHaveBeenCalledTimes(1)
    expect(warmVoiceReleased()).toBe(true)
  })

  it('releases a late microphone open without taking voice back from the newer chat', async () => {
    const a = composer('a')
    const b = composer('b')
    const opening = Promise.withResolvers<void>()
    const stopping = Promise.withResolvers<null>()
    handle.start.mockReturnValueOnce(opening.promise)
    handle.stop.mockReturnValueOnce(stopping.promise)

    act(() => a.result.current.dictate())
    await act(async () => b.result.current.startConversation())
    expect(b.result.current.voiceConversationActive).toBe(true)

    await act(async () => opening.resolve())
    await act(async () => stopping.resolve(null))
    expect(a.result.current.voiceStatus).toBe('idle')
    expect(b.result.current.voiceConversationActive).toBe(true)
    expect(handle.cancel).toHaveBeenCalledTimes(1)
  })

  it.each(['a', 'b'])('keeps the latest dictation when chat %s opens first', async first => {
    const a = composer('a')
    const b = composer('b')
    const openA = Promise.withResolvers<void>()
    const openB = Promise.withResolvers<void>()
    handle.start.mockReturnValueOnce(openA.promise).mockReturnValueOnce(openB.promise)

    act(() => a.result.current.dictate())
    act(() => b.result.current.dictate())
    expect(handle.start).toHaveBeenCalledTimes(2)

    const openings = first === 'a' ? [openA, openB] : [openB, openA]
    for (const opening of openings) {
      await act(async () => opening.resolve())
    }

    expect(b.result.current.voiceStatus).toBe('recording')
    expect(a.result.current.voiceStatus).toBe('idle')
    expect(handle.cancel).toHaveBeenCalledTimes(1)
  })

  it('moves voice between windows', async () => {
    const otherWindow = new BroadcastChannel('hermes:voice-owner')
    const heard: unknown[] = []
    otherWindow.onmessage = ({ data }) => heard.push(data)
    const a = composer('a')

    await act(async () => a.result.current.startConversation())
    await vi.waitFor(() => expect(heard).toContainEqual({ claim: expect.objectContaining({ conversation: true }) }))

    // An earlier click in the other window can arrive after our own claim.
    const witness = new BroadcastChannel('hermes:voice-owner')
    const delivered = Promise.withResolvers<void>()
    witness.onmessage = () => delivered.resolve()
    otherWindow.postMessage({ claim: { conversation: false, token: 'other-window:1', startedAt: 1 } })
    await act(async () => delivered.promise)
    witness.close()
    expect(a.result.current.voiceConversationActive).toBe(true)

    await act(async () => otherWindow.postMessage({ claim: { conversation: true, token: 'other-window:2' } }))
    await vi.waitFor(() => expect(a.result.current.voiceConversationActive).toBe(false))
    // The other window's call holds the wake word; this window's warm voice is still its own to release.
    expect(spies.resume).not.toHaveBeenCalled()
    expect(warmVoiceReleased()).toBe(true)
    otherWindow.close()
  })
})
