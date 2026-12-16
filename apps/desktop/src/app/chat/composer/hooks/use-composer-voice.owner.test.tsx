// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { useComposerVoice } from './use-composer-voice'

const spies = vi.hoisted(() => ({ lease: vi.fn(async () => undefined), resume: vi.fn(async () => undefined) }))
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
})

describe('one voice conversation at a time (#170929)', () => {
  it('moves voice from chat A to chat B', async () => {
    const a = composer('a')
    const b = composer('b')

    await act(async () => a.result.current.startConversation())
    expect(a.result.current.voiceConversationActive).toBe(true)

    await act(async () => b.result.current.startConversation())
    expect(a.result.current.voiceConversationActive).toBe(false)
    expect(b.result.current.voiceConversationActive).toBe(true)
  })

  it('can move back and forth across three chats', async () => {
    const chats = [composer('a'), composer('b'), composer('c')]

    for (const next of [0, 1, 2, 0]) {
      await act(async () => chats[next]!.result.current.startConversation())
      expect(chats.map(chat => chat.result.current.voiceConversationActive)).toEqual(chats.map((_, i) => i === next))
    }
  })

  it('does not release the wake word or warm voice from under the new owner', async () => {
    const a = composer('a')
    const b = composer('b')

    await act(async () => a.result.current.startConversation())
    vi.clearAllMocks()
    await act(async () => b.result.current.startConversation())

    expect(spies.resume).not.toHaveBeenCalled()
    expect(spies.lease).not.toHaveBeenCalledWith(expect.anything(), false)

    await act(async () => b.result.current.endConversation())
    expect(spies.resume).toHaveBeenCalledTimes(1)
    expect(spies.lease).toHaveBeenCalledWith(expect.anything(), false)
  })

  it('hands over to dictation in another chat and re-arms the wake word', async () => {
    handle.start.mockImplementationOnce(async () => {
      handle.recording = true
    })
    const a = composer('a')
    const b = composer('b')

    await act(async () => a.result.current.startConversation())
    vi.mocked(spies.resume).mockClear()
    await act(async () => b.result.current.dictate())

    expect(a.result.current.voiceConversationActive).toBe(false)
    expect(spies.resume).toHaveBeenCalledTimes(1)
    handle.recording = false
  })
})
