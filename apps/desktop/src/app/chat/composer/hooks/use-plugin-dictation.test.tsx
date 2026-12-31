import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { type DictationHandle, startComposerDictation } from '@/lib/composer-dictation'

import type { MicRecording } from './use-mic-recorder'
import { usePluginDictation } from './use-plugin-dictation'
import { type DictationDestination, useVoiceRecorder } from './use-voice-recorder'

const mic = vi.hoisted(() => ({
  handle: {
    cancel: vi.fn(),
    start: vi.fn(),
    stop: vi.fn<() => Promise<MicRecording | null>>()
  },
  recording: { value: false }
}))

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: mic.handle,
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    get recording() {
      return mic.recording.value
    }
  })
}))
vi.mock('../scope', () => ({ useComposerScope: () => ({ connectionId: 'local', profile: 'test' }) }))
vi.mock('@/hermes', () => ({ resolveOwnerNow: () => ({ connectionId: 'local', profile: 'test' }) }))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: vi.fn().mockResolvedValue(true) }))
vi.mock('@/lib/voice-client-direct', () => ({ fetchVoiceClientConfigFor: vi.fn().mockResolvedValue(null) }))
vi.mock('@/store/desktop-metrics', () => ({ recordFeatureUse: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock(import('@/api/client'), async importOriginal => ({
  ...(await importOriginal()),
  hermesApiAs: vi.fn().mockResolvedValue({})
}))

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

beforeEach(() => {
  mic.recording.value = false
  mic.handle.cancel.mockReset()
  mic.handle.start.mockReset().mockImplementation(async () => {
    mic.recording.value = true
  })
  mic.handle.stop.mockReset().mockImplementation(async () => {
    mic.recording.value = false

    return { audio: new Blob(['x']), durationMs: 500, heardSpeech: true }
  })
})

afterEach(cleanup)

describe('plugin dictation routing', () => {
  it('claims exactly the addressed recorder and drops callbacks after a session switch', () => {
    let destination: DictationDestination | undefined

    const recorder = {
      hasDictation: vi.fn(() => false),
      voiceStatus: 'idle',
      start: vi.fn(async (value: DictationDestination) => {
        destination = value
      }),
      stop: vi.fn(async () => undefined),
      cancel: vi.fn()
    } as unknown as ReturnType<typeof useVoiceRecorder>

    const recipient = { onTranscript: vi.fn(), onState: vi.fn() }

    const hook = renderHook(
      ({ sessionId }) => usePluginDictation({ target: 'main', sessionId, disabled: false, recorder }),
      { initialProps: { sessionId: 'a' } }
    )

    expect(startComposerDictation('tile:other', recipient)).toBeNull()
    let handle: DictationHandle | null = null
    act(() => {
      handle = startComposerDictation('main', recipient)
    })
    expect(handle).not.toBeNull()
    expect(destination?.allowSend).toBe(false)
    expect(startComposerDictation('main', recipient)).toBeNull()
    act(() => {
      destination!.onTranscript('Comment only')
      handle!.stop()
    })
    expect(recipient.onTranscript).toHaveBeenCalledWith('Comment only')
    expect(recorder.stop).toHaveBeenCalledOnce()
    hook.rerender({ sessionId: 'b' })
    expect(recorder.cancel).toHaveBeenCalledOnce()
    destination!.onTranscript('Late result')
    handle!.stop()
    expect(recipient.onTranscript).toHaveBeenCalledTimes(1)
    expect(recorder.stop).toHaveBeenCalledOnce()
    hook.unmount()
    expect(startComposerDictation('main', recipient)).toBeNull()
  })

  it('rejects a disabled or synchronously occupied recorder (including idle status during mic open) and allows a new take after completion', () => {
    let destination: DictationDestination | undefined
    let occupied = true

    const recorder = {
      hasDictation: vi.fn(() => occupied),
      // Deliberately `'idle'` while `hasDictation()` is true: models a pending microphone permission prompt.
      voiceStatus: 'idle',
      start: vi.fn(async (value: DictationDestination) => {
        destination = value
      }),
      stop: vi.fn(),
      cancel: vi.fn()
    } as unknown as ReturnType<typeof useVoiceRecorder>

    const recipient = { onTranscript: vi.fn(), onState: vi.fn() }

    const hook = renderHook(
      ({ canTranscribe, disabled, voiceConversationActive }) =>
        usePluginDictation({
          canTranscribe,
          disabled,
          recorder,
          sessionId: 'a',
          target: 'main',
          voiceConversationActive
        }),
      { initialProps: { canTranscribe: true, disabled: false, voiceConversationActive: false } }
    )

    expect(startComposerDictation('main', recipient)).toBeNull()
    expect(recorder.start).not.toHaveBeenCalled()

    occupied = false
    hook.rerender({ canTranscribe: true, disabled: true, voiceConversationActive: false })
    expect(startComposerDictation('main', recipient)).toBeNull()
    hook.rerender({ canTranscribe: true, disabled: false, voiceConversationActive: true })
    expect(startComposerDictation('main', recipient)).toBeNull()
    hook.rerender({ canTranscribe: false, disabled: false, voiceConversationActive: false })
    expect(startComposerDictation('main', recipient)).toBeNull()
    hook.rerender({ canTranscribe: true, disabled: false, voiceConversationActive: false })
    expect(startComposerDictation('main', recipient)).not.toBeNull()
    act(() => destination!.onState?.('idle'))
    expect(startComposerDictation('main', recipient)).not.toBeNull()
  })

  it('blocks plugin dictation while an ordinary take is still acquiring the microphone and lets the ordinary take finish', async () => {
    const micReady = Promise.withResolvers<void>()
    mic.handle.start.mockImplementationOnce(async () => {
      await micReady.promise
      mic.recording.value = true
    })
    const insertText = vi.fn()
    const transcribe = vi.fn(async () => 'Ordinary composer speech')
    const pluginRecipient = { onTranscript: vi.fn(), onState: vi.fn() }

    const hook = renderHook(
      () => {
        const recorder = useVoiceRecorder({
          focusInput: vi.fn(),
          onTranscribeAudio: transcribe,
          onTranscript: insertText
        })
        usePluginDictation({ target: 'main', sessionId: 'a', disabled: false, recorder })

        return recorder
      },
      { wrapper }
    )

    // Start ordinary composer dictation — mic permission is still pending so UI status stays idle.
    act(() => hook.result.current.dictate())
    expect(hook.result.current.voiceStatus).toBe('idle')
    expect(hook.result.current.hasDictation()).toBe(true)

    // Plugin dictation must see synchronous ownership and refuse without touching the recorder.
    expect(startComposerDictation('main', pluginRecipient)).toBeNull()
    expect(pluginRecipient.onState).not.toHaveBeenCalled()

    // Permission resolves and the ordinary take finishes cleanly into the composer.
    await act(async () => {
      micReady.resolve()
      await Promise.resolve()
    })
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('recording'))

    act(() => hook.result.current.dictate())
    await waitFor(() => expect(insertText).toHaveBeenCalledExactlyOnceWith('Ordinary composer speech'))
    expect(pluginRecipient.onTranscript).not.toHaveBeenCalled()
  })

  it('prevents stopAndSend from submitting spoken words or an existing draft during a plugin take', async () => {
    let draft = 'Pre-existing draft text'
    const submitDraft = vi.fn()
    const insertText = vi.fn((text: string) => {
      draft = `${draft} ${text}`
    })
    const onTranscriptAndSend = vi.fn((text: string) => {
      const spoken = text.trim()

      if (spoken) {
        insertText(spoken)
        submitDraft(draft)

        return
      }

      if (draft) {
        submitDraft(draft)
      }
    })
    const transcribe = vi.fn<() => Promise<string>>()
    const pluginRecipient = { onTranscript: vi.fn(), onState: vi.fn() }

    const hook = renderHook(
      () => {
        const recorder = useVoiceRecorder({
          focusInput: vi.fn(),
          onTranscribeAudio: transcribe,
          onTranscript: insertText,
          onTranscriptAndSend
        })
        usePluginDictation({ target: 'main', sessionId: 'a', disabled: false, recorder })

        return recorder
      },
      { wrapper }
    )

    // 1. Plugin take with spoken words reaching stopAndSend.
    transcribe.mockResolvedValueOnce('Plugin note')
    let handle: DictationHandle | null = null
    act(() => {
      handle = startComposerDictation('main', pluginRecipient)
    })
    expect(handle).not.toBeNull()
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('recording'))

    act(() => hook.result.current.stopAndSend())
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('idle'))

    expect(pluginRecipient.onTranscript).toHaveBeenCalledExactlyOnceWith('Plugin note')
    expect(insertText).not.toHaveBeenCalled()
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
    expect(submitDraft).not.toHaveBeenCalled()
    expect(draft).toBe('Pre-existing draft text')

    // 2. Plugin take with empty speech reaching stopAndSend while draft still exists.
    transcribe.mockResolvedValueOnce('')
    act(() => {
      handle = startComposerDictation('main', pluginRecipient)
    })
    expect(handle).not.toBeNull()
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('recording'))

    act(() => hook.result.current.stopAndSend())
    await waitFor(() => expect(hook.result.current.voiceStatus).toBe('idle'))

    expect(pluginRecipient.onTranscript).toHaveBeenCalledTimes(1)
    expect(onTranscriptAndSend).not.toHaveBeenCalled()
    expect(submitDraft).not.toHaveBeenCalled()
    expect(draft).toBe('Pre-existing draft text')
  })
})
