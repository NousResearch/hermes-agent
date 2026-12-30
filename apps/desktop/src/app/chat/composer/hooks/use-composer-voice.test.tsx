import { act, cleanup, renderHook } from '@testing-library/react'
import type * as Nanostores from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { takeVoiceConversationStart } from '@/store/composer'
import { $voiceLiveStatus } from '@/store/voice-live'
import { cancelWakeUtteranceOffer, peekWakeUtteranceOffer, takeWakeUtteranceOffer } from '@/store/wake-word'

import { useComposerVoice } from './use-composer-voice'

const mocks = vi.hoisted(() => ({
  cancelDictation: vi.fn(),
  clearDraft: vi.fn(),
  conversationLeases: [] as Array<undefined | (() => unknown)>,
  conversationSubmits: [] as Array<(text: string) => Promise<void>>,
  endConversation: vi.fn(async () => undefined),
  finishDictation: vi.fn(async (): Promise<void> => undefined),
  leaveDictation: vi.fn(),
  liveAsides: [] as Array<undefined | ((text: string) => Promise<boolean> | boolean)>,
  liveSteers: [] as Array<undefined | ((text: string) => Promise<boolean> | boolean)>,
  onSubmit: vi.fn(async () => true),
  resetBrowseState: vi.fn(),
  triggerHaptic: vi.fn(),
  voiceStatus: 'idle' as 'idle' | 'recording' | 'transcribing'
}))

vi.mock('@nanostores/react', () => ({
  useStore: (store: unknown) => store
}))

vi.mock('nanostores', async () => {
  const actual = await vi.importActual<typeof Nanostores>('nanostores')

  const isStore = (dep: unknown) => typeof (dep as { listen?: unknown } | null)?.listen === 'function'

  // The stores mocked below are plain values, which a real `computed` cannot listen to: those
  // derive to their function. Real stores loaded along the way keep the real `computed`.
  return {
    ...actual,
    computed: (deps: unknown, fn: unknown) =>
      [deps].flat().every(isStore) ? actual.computed(deps as never, fn as never) : fn
  }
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
  isFreshDraftScope: (key: string | null | undefined) => typeof key === 'string' && key.startsWith('__new__'),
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
  cancelWakeUtteranceOffer: vi.fn(() => undefined),
  pauseWakeWord: vi.fn(async () => undefined),
  peekWakeUtteranceOffer: vi.fn(() => null),
  resumeWakeAfterVoice: vi.fn(async () => undefined),
  takeWakeUtteranceOffer: vi.fn(() => null)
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
  useVoiceConversation: ({
    captureLease,
    onSubmit
  }: {
    captureLease?: () => unknown
    onSubmit: (text: string) => Promise<void>
  }) => {
    mocks.conversationSubmits.push(onSubmit)
    mocks.conversationLeases.push(captureLease)

    return {
      end: mocks.endConversation,
      levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
      muted: false,
      start: vi.fn(async () => undefined),
      status: 'idle',
      stopTurn: vi.fn(),
      toggleMute: vi.fn()
    }
  }
}))

vi.mock('./use-voice-live-conversation', () => ({
  useVoiceLiveConversation: ({
    onAside,
    onSteer
  }: {
    onAside?: (text: string) => Promise<boolean> | boolean
    onSteer?: (text: string) => Promise<boolean> | boolean
  }) => {
    mocks.liveAsides.push(onAside)
    mocks.liveSteers.push(onSteer)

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
  useVoiceRecorder: () => ({
    cancel: mocks.cancelDictation,
    dictate: vi.fn(),
    finishDictation: mocks.finishDictation,
    hasDictation: () => mocks.voiceStatus !== 'idle',
    leave: mocks.leaveDictation,
    voiceActivityState: {
      elapsedSeconds: 0,
      levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
      status: mocks.voiceStatus
    },
    voiceStatus: mocks.voiceStatus
  })
}))

describe('useComposerVoice voice submission', () => {
  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
    mocks.conversationLeases.length = 0
    mocks.conversationSubmits.length = 0
    mocks.liveAsides.length = 0
    mocks.liveSteers.length = 0
    mocks.voiceStatus = 'idle'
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
          onSubmit: mocks.onSubmit,
          onTranscribeAudio: vi.fn(async () => ''),
          sessionId: 'session-1',
          sessionKey: 'session-1',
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

  it('lets go of active dictation and ends a voice conversation when the chat switches', async () => {
    mocks.voiceStatus = 'recording'

    const hook = renderHook(
      ({ handoff, sessionKey }: { handoff: boolean; sessionKey: string }) =>
        useComposerVoice({
          busy: false,
          clearDraft: mocks.clearDraft,
          disabled: false,
          focusInput: vi.fn(),
          insertText: vi.fn(),
          onSubmit: mocks.onSubmit,
          onTranscribeAudio: vi.fn(async () => ''),
          sessionId: sessionKey,
          sessionHandoff: handoff,
          sessionKey,
          target: 'tile:test'
        }),
      { initialProps: { handoff: false, sessionKey: 'session-a' } }
    )

    await act(async () => hook.result.current.startConversation())
    expect(hook.result.current.voiceConversationActive).toBe(true)

    hook.rerender({ handoff: false, sessionKey: 'session-b' })
    await act(async () => {})

    // ChatBar stays mounted across the switch (HADESK-620); the recording must
    // not settle its transcript into the newly visible chat.
    expect(mocks.leaveDictation).toHaveBeenCalledTimes(1)
    expect(mocks.endConversation).toHaveBeenCalledTimes(1)
    expect(hook.result.current.voiceConversationActive).toBe(false)
  })

  it.each(['switch', 'cancel', 'end'])('drops a pending Talk hand-off on %s', async action => {
    mocks.voiceStatus = 'recording'
    const pending = Promise.withResolvers<void>()
    mocks.finishDictation.mockReturnValueOnce(pending.promise)
    const hook = renderHook(
      sessionKey =>
        useComposerVoice({
          busy: false,
          clearDraft: mocks.clearDraft,
          disabled: false,
          focusInput: vi.fn(),
          insertText: vi.fn(),
          onSubmit: mocks.onSubmit,
          onTranscribeAudio: vi.fn(),
          sessionId: sessionKey,
          sessionKey,
          target: 'tile:test'
        }),
      { initialProps: 'session-a' }
    )

    act(() => hook.result.current.startConversation())
    if (action === 'switch') {
      hook.rerender('session-b')
    } else {
      act(() => (action === 'cancel' ? hook.result.current.cancelDictation() : hook.result.current.endConversation()))
    }

    await act(async () => pending.resolve())
    expect(hook.result.current.voiceConversationActive).toBe(false)
  })

  it('Talk while dictating: dictation turns off and its words land first, then the call starts and keeps them', async () => {
    mocks.voiceStatus = 'recording'
    let landed!: () => void
    const insertText = vi.fn()

    mocks.finishDictation.mockImplementationOnce(
      () =>
        new Promise<void>(resolve => {
          landed = () => {
            insertText('what I dictated')
            mocks.voiceStatus = 'idle'
            resolve()
          }
        })
    )

    const hook = renderHook(() =>
      useComposerVoice({
        busy: false,
        clearDraft: mocks.clearDraft,
        disabled: false,
        focusInput: vi.fn(),
        insertText,
        onSubmit: mocks.onSubmit,
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-1',
        sessionKey: 'session-1',
        target: 'tile:test'
      })
    )

    act(() => hook.result.current.startConversation())
    // A second press during the hand-off is the same hand-off, not a second mic.
    act(() => hook.result.current.startConversation())

    // The dictation mic is still being released: the call must not open its own yet.
    expect(mocks.finishDictation).toHaveBeenCalledTimes(1)
    expect(hook.result.current.voiceConversationActive).toBe(false)

    await act(async () => landed())

    expect(insertText).toHaveBeenCalledWith('what I dictated')
    expect(hook.result.current.voiceConversationActive).toBe(true)

    // The call's spoken turns never clear the dictated words out of the draft.
    await act(async () => mocks.conversationSubmits.at(-1)!('hello there'))
    expect(mocks.onSubmit).toHaveBeenCalledWith('hello there', { voiceTurn: true })
    expect(mocks.clearDraft).not.toHaveBeenCalled()
  })

  it('keeps voice running through a fresh-draft → created-session handoff', () => {
    mocks.voiceStatus = 'recording'

    const hook = renderHook(
      ({ handoff, sessionKey }: { handoff: boolean; sessionKey: string }) =>
        useComposerVoice({
          busy: false,
          clearDraft: mocks.clearDraft,
          disabled: false,
          focusInput: vi.fn(),
          insertText: vi.fn(),
          onSubmit: mocks.onSubmit,
          onTranscribeAudio: vi.fn(async () => ''),
          sessionId: sessionKey,
          sessionHandoff: handoff,
          sessionKey,
          target: 'tile:test'
        }),
      { initialProps: { handoff: false, sessionKey: '__new__:draft' } }
    )

    hook.rerender({ handoff: true, sessionKey: 'stored-created' })

    expect(mocks.leaveDictation).not.toHaveBeenCalled()
    expect(mocks.endConversation).not.toHaveBeenCalled()
  })

  it('words a live voice kept to itself steer the running turn as the user said them, marked said to a live voice', async () => {
    const onSteerHidden = vi.fn(async () => true)

    renderHook(() =>
      useComposerVoice({
        busy: true,
        clearDraft: mocks.clearDraft,
        disabled: false,
        focusInput: vi.fn(),
        insertText: vi.fn(),
        onSteerHidden,
        onSubmit: mocks.onSubmit,
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-1',
        sessionKey: 'session-1',
        target: 'tile:test'
      })
    )

    await act(async () => {
      await mocks.liveAsides.at(-1)?.('  Actually, swap Paris\nfor Rome. ')
    })

    // The steer row is what the chat shows: the backend frames it for the model in its copy only.
    expect(onSteerHidden).toHaveBeenCalledWith('Actually, swap Paris for Rome.', { mode: 'live', spoken: true })
  })

  it("a live voice's steer redirects the turn marked said to a live voice, so its row marks where the new answer starts", async () => {
    const onSteer = vi.fn(async () => true)

    renderHook(() =>
      useComposerVoice({
        busy: true,
        clearDraft: mocks.clearDraft,
        disabled: false,
        focusInput: vi.fn(),
        insertText: vi.fn(),
        onSteer,
        onSubmit: mocks.onSubmit,
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-1',
        sessionKey: 'session-1',
        target: 'tile:test'
      })
    )

    await act(async () => {
      await mocks.liveSteers.at(-1)?.('Swap Paris for Rome')
    })

    expect(onSteer).toHaveBeenCalledWith('Swap Paris for Rome', 'interrupt', { mode: 'live', spoken: true })
  })
})

describe('useComposerVoice wake handoff ownership and engine gating', () => {
  const wakeOffer = (ownerKey = 'default', lease: unknown = { state: 'offered' }) => ({
    connectionId: null,
    generation: 1,
    lease,
    ownerKey,
    profile: 'default',
    request: vi.fn()
  })

  const renderComposer = () =>
    renderHook(() =>
      useComposerVoice({
        busy: false,
        clearDraft: mocks.clearDraft,
        disabled: false,
        focusInput: vi.fn(),
        insertText: vi.fn(),
        onSubmit: mocks.onSubmit,
        onTranscribeAudio: vi.fn(async () => ''),
        sessionId: 'session-1',
        sessionKey: 'session-1',
        target: 'main'
      })
    )

  beforeEach(() => {
    $apiRequestScope.set({ connectionId: null, profile: null })
    $voiceLiveStatus.set(null)
    vi.mocked(peekWakeUtteranceOffer).mockReturnValue(null)
    vi.mocked(takeWakeUtteranceOffer).mockReturnValue(null)
    vi.mocked(takeVoiceConversationStart).mockReturnValue(false)
  })

  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
    $apiRequestScope.set({ connectionId: null, profile: null })
    $voiceLiveStatus.set(null)
    vi.mocked(peekWakeUtteranceOffer).mockReturnValue(null)
    vi.mocked(takeWakeUtteranceOffer).mockReturnValue(null)
    vi.mocked(takeVoiceConversationStart).mockReturnValue(false)
    vi.mocked(cancelWakeUtteranceOffer).mockImplementation(() => undefined)
  })

  it('claims a wake offer for the matching owner only when the chained take starts', async () => {
    const lease = { state: 'offered' }
    let pending: ReturnType<typeof wakeOffer> | null = wakeOffer('default', lease)
    vi.mocked(peekWakeUtteranceOffer).mockImplementation(() => pending as never)
    vi.mocked(takeWakeUtteranceOffer).mockImplementation(() => {
      const taken = pending
      pending = null

      return taken as never
    })
    vi.mocked(takeVoiceConversationStart).mockReturnValue(true)

    const hook = renderComposer()
    await act(async () => {})

    expect(hook.result.current.voiceConversationActive).toBe(true)
    expect(cancelWakeUtteranceOffer).not.toHaveBeenCalled()
    expect(takeWakeUtteranceOffer).not.toHaveBeenCalled()

    const captureLease = mocks.conversationLeases.at(-1)

    expect(captureLease).toBeTypeOf('function')
    expect(captureLease!()).toBe(lease)
    expect(takeWakeUtteranceOffer).toHaveBeenCalledOnce()
    expect(captureLease!()).toBeNull()
  })

  it('leaves the start request and offer alone when the offer belongs to another owner', async () => {
    vi.mocked(peekWakeUtteranceOffer).mockReturnValue(wakeOffer('other') as never)
    vi.mocked(takeVoiceConversationStart).mockReturnValue(true)

    const hook = renderComposer()
    await act(async () => {})

    expect(hook.result.current.voiceConversationActive).toBe(false)
    expect(takeVoiceConversationStart).not.toHaveBeenCalled()
    expect(takeWakeUtteranceOffer).not.toHaveBeenCalled()
    expect(cancelWakeUtteranceOffer).not.toHaveBeenCalled()
  })

  it('does not claim an offer whose owner does not match the running call', async () => {
    vi.mocked(takeVoiceConversationStart).mockReturnValue(true)

    const hook = renderComposer()
    await act(async () => {})

    expect(hook.result.current.voiceConversationActive).toBe(true)
    vi.mocked(peekWakeUtteranceOffer).mockReturnValue(wakeOffer('other') as never)

    expect(mocks.conversationLeases.at(-1)!()).toBeNull()
    expect(takeWakeUtteranceOffer).not.toHaveBeenCalled()
  })

  it('cancels a matching wake offer when the live engine is selected', async () => {
    $voiceLiveStatus.set({
      available: true,
      engines: {
        'gpt-live': { available: true, model: 'm', reason: null, source: null, voice: 'v' }
      },
      greeting: false,
      mode: 'gpt-live',
      model: 'm',
      reason: null,
      selected: 'gpt-live',
      voice: 'v'
    } as never)
    let pending: ReturnType<typeof wakeOffer> | null = wakeOffer()
    vi.mocked(peekWakeUtteranceOffer).mockImplementation(() => pending as never)
    vi.mocked(takeWakeUtteranceOffer).mockImplementation(() => {
      const taken = pending
      pending = null

      return taken as never
    })
    vi.mocked(cancelWakeUtteranceOffer).mockImplementation(() => {
      pending = null
    })
    vi.mocked(takeVoiceConversationStart).mockReturnValue(true)

    const hook = renderComposer()
    await act(async () => {})

    expect(hook.result.current.voiceConversationActive).toBe(true)
    expect(cancelWakeUtteranceOffer).toHaveBeenCalledOnce()
    expect(takeWakeUtteranceOffer).not.toHaveBeenCalled()
    expect(mocks.conversationLeases.at(-1)!()).toBeNull()
  })

  it("leaves another owner's offer untouched when the live engine starts", async () => {
    $voiceLiveStatus.set({
      available: true,
      engines: {
        'gpt-live': { available: true, model: 'm', reason: null, source: null, voice: 'v' }
      },
      greeting: false,
      mode: 'gpt-live',
      model: 'm',
      reason: null,
      selected: 'gpt-live',
      voice: 'v'
    } as never)
    vi.mocked(peekWakeUtteranceOffer).mockReturnValue(wakeOffer('other') as never)

    const hook = renderComposer()
    await act(async () => {
      await hook.result.current.startConversation()
    })

    expect(hook.result.current.voiceConversationActive).toBe(true)
    expect(cancelWakeUtteranceOffer).not.toHaveBeenCalled()
    expect(takeWakeUtteranceOffer).not.toHaveBeenCalled()
    expect(mocks.conversationLeases.at(-1)!()).toBeNull()
  })

  it('releases an unclaimed offer when the call ends before consuming it', async () => {
    let pending: ReturnType<typeof wakeOffer> | null = wakeOffer()
    vi.mocked(peekWakeUtteranceOffer).mockImplementation(() => pending as never)
    vi.mocked(cancelWakeUtteranceOffer).mockImplementation(() => {
      pending = null
    })
    vi.mocked(takeVoiceConversationStart).mockReturnValue(true)

    const hook = renderComposer()
    await act(async () => {})
    expect(hook.result.current.voiceConversationActive).toBe(true)

    await act(async () => hook.result.current.endConversation())

    expect(cancelWakeUtteranceOffer).toHaveBeenCalledOnce()
  })
})
