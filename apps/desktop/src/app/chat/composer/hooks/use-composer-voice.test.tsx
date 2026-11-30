import { act, cleanup, renderHook } from '@testing-library/react'
import type * as Nanostores from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useComposerVoice } from './use-composer-voice'

const mocks = vi.hoisted(() => ({
  clearDraft: vi.fn(),
  conversationSubmits: [] as Array<(text: string) => Promise<void>>,
  onSubmit: vi.fn(async () => true),
  recorderOnTranscript: { current: null as null | ((text: string) => void) },
  resetBrowseState: vi.fn(),
  triggerHaptic: vi.fn()
}))

vi.mock('@nanostores/react', () => ({
  useStore: (store: unknown) => store
}))

vi.mock('nanostores', async () => {
  const actual = await vi.importActual<typeof Nanostores>('nanostores')

  return { ...actual, computed: (deps: unknown, fn: unknown) => fn }
})

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      assistant: { thread: { readAloudFailed: '' } },
      notifications: { voice: { sayStopToEnd: () => '' } },
      settings: { config: { autosaveFailed: '' } }
    }
  })
}))

vi.mock('@/lib/haptics', () => ({
  triggerHaptic: mocks.triggerHaptic
}))

vi.mock('@/lib/spoken-reply', () => ({
  adoptSpokenReplySession: vi.fn(),
  markAssistantIdSpoken: vi.fn(),
  resolveSpokenReply: vi.fn(() => null)
}))

vi.mock('@/lib/tts-lease', () => ({
  CONVERSATION_LEASE: 'conversation',
  READ_ALOUD_LEASE: 'read-aloud',
  syncTtsLease: vi.fn(async () => undefined)
}))

vi.mock('@/lib/wake-indicator', () => ({
  clearWakeIndicator: vi.fn(),
  syncWakeIndicatorWithVoice: vi.fn(() => false)
}))

vi.mock('@/store/composer', () => ({
  $voiceConversationStartRequest: { get: () => null },
  takeVoiceConversationStart: vi.fn(() => false)
}))

vi.mock('@/store/composer-input-history', () => ({
  resetBrowseState: mocks.resetBrowseState
}))

vi.mock('@/store/gateway', () => ({
  $gateway: { get: () => null }
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

vi.mock('@/store/voice-prefs', () => ({
  $autoSpeakReplies: { get: () => false },
  $voiceStopPhrase: { get: () => null },
  setAutoSpeakReplies: vi.fn(async () => undefined)
}))

vi.mock('@/store/wake-word', () => ({
  resumeWakeAfterVoice: vi.fn(async () => undefined)
}))

vi.mock('../focus', () => ({
  onComposerDictationRequest: vi.fn(() => () => undefined),
  onComposerVoiceToggleRequest: vi.fn(() => () => undefined)
}))

vi.mock('../scope', () => ({
  useComposerScope: () => ({ $messages: { get: () => [] } }),
  useComposerSurfaceId: () => null
}))

vi.mock('./use-auto-speak-replies', () => ({
  useAutoSpeakReplies: vi.fn()
}))

vi.mock('./use-voice-conversation', () => ({
  useVoiceConversation: ({ onSubmit }: { onSubmit: (text: string) => Promise<void> }) => {
    mocks.conversationSubmits.push(onSubmit)

    return {
      end: vi.fn(async () => undefined),
      levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
      muted: false,
      start: vi.fn(async () => undefined),
      status: 'idle',
      stopTurn: vi.fn(),
      toggleMute: vi.fn()
    }
  }
}))

vi.mock('./use-voice-recorder', () => ({
  useVoiceRecorder: (args: { onTranscript: (text: string) => void }) => {
    mocks.recorderOnTranscript.current = args.onTranscript

    return {
      dictate: vi.fn(),
      voiceActivityState: {
        elapsedSeconds: 0,
        levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
        status: 'idle'
      },
      voiceStatus: 'idle'
    }
  }
}))

describe('useComposerVoice voice submission', () => {
  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
    mocks.conversationSubmits.length = 0
  })

  it('uses live busy state when a retained voice callback submits after barge-in', async () => {
    const hook = renderHook(
      ({ busy }) =>
        useComposerVoice({
          busy,
          clearDraft: mocks.clearDraft,
          disabled: false,
          focusInput: vi.fn(),
          insertText: vi.fn(),
          maxRecordingSeconds: 60,
          onSubmit: mocks.onSubmit,
          onTranscribeAudio: vi.fn(async () => ''),
          sessionId: 'session-1',
          target: 'tile:test'
        }),
      { initialProps: { busy: true } }
    )

    const retainedSubmit = mocks.conversationSubmits[0]

    hook.rerender({ busy: false })
    await act(async () => retainedSubmit('change direction'))

    expect(mocks.onSubmit).toHaveBeenCalledWith('change direction', { voiceTurn: true })
    expect(mocks.clearDraft).toHaveBeenCalledTimes(1)
    expect(mocks.resetBrowseState).toHaveBeenCalledWith('session-1')
    expect(mocks.triggerHaptic).toHaveBeenCalledWith('submit')

    hook.rerender({ busy: true })
    await act(async () => retainedSubmit('do not double-submit'))

    expect(mocks.onSubmit).toHaveBeenCalledTimes(1)
    expect(mocks.clearDraft).toHaveBeenCalledTimes(1)
  })

  it('submits the transcript as a turn when dictation_submit_mode is direct', async () => {
    const insertText = vi.fn()

    renderHook(() =>
      useComposerVoice({
        busy: false,
        clearDraft: mocks.clearDraft,
        dictationSubmitMode: 'direct',
        disabled: false,
        focusInput: vi.fn(),
        insertText,
        maxRecordingSeconds: 60,
        onSubmit: mocks.onSubmit,
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-1',
        target: 'tile:test'
      })
    )

    await act(async () => mocks.recorderOnTranscript.current?.('dit is een dictaat'))

    expect(mocks.onSubmit).toHaveBeenCalledWith('dit is een dictaat', { voiceTurn: true })
    expect(insertText).not.toHaveBeenCalled()
  })

  it('keeps the transcript in the composer in draft mode', async () => {
    const insertText = vi.fn()

    renderHook(() =>
      useComposerVoice({
        busy: false,
        clearDraft: mocks.clearDraft,
        disabled: false,
        focusInput: vi.fn(),
        insertText,
        maxRecordingSeconds: 60,
        onSubmit: mocks.onSubmit,
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-1',
        target: 'tile:test'
      })
    )

    await act(async () => mocks.recorderOnTranscript.current?.('bewerk mij'))

    expect(insertText).toHaveBeenCalledWith('bewerk mij')
    expect(mocks.onSubmit).not.toHaveBeenCalled()
  })

  it('falls back to the draft when the agent is busy in direct mode', async () => {
    const insertText = vi.fn()

    renderHook(() =>
      useComposerVoice({
        busy: true,
        clearDraft: mocks.clearDraft,
        dictationSubmitMode: 'direct',
        disabled: false,
        focusInput: vi.fn(),
        insertText,
        maxRecordingSeconds: 60,
        onSubmit: mocks.onSubmit,
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-1',
        target: 'tile:test'
      })
    )

    await act(async () => mocks.recorderOnTranscript.current?.('niet nu'))

    expect(insertText).toHaveBeenCalledWith('niet nu')
    expect(mocks.onSubmit).not.toHaveBeenCalled()
  })
})
