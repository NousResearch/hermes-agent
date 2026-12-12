import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { useVoiceConversation } from './use-voice-conversation'

const mocks = vi.hoisted(() => {
  let deferStreamStart = false
  let deferFallbackPlayback = false
  let onSilence: null | (() => void) = null
  let resolveFallbackPlayback: null | ((played: boolean) => void) = null
  let resolveStreamStart: null | (() => void) = null
  let resolveSpeech: null | ((outcome: 'done' | 'fallback') => void) = null
  let streamAvailable = true

  const stopVoicePlayback = vi.fn(() => {
    const current = $voicePlayback.get()
    $voicePlayback.set({ ...current, sequence: current.sequence + 1, status: 'idle' })
  })

  const playSpeechText = vi.fn(() => {
    stopVoicePlayback()

    if (deferFallbackPlayback) {
      return new Promise<boolean>(resolve => {
        resolveFallbackPlayback = resolve
      })
    }

    return Promise.resolve(true)
  })

  const handle = {
    cancel: vi.fn(),
    start: vi.fn(async (options: { onSilence: () => void }) => {
      onSilence = options.onSilence
    }),
    stop: vi.fn(async () => ({
      audio: new Blob(['voice'], { type: 'audio/webm' }),
      heardSpeech: true
    }))
  }

  return {
    // The interruption listener: each call arms one.
    bargeMonitor: vi.fn(() => vi.fn()),
    continueStreamStart() {
      resolveStreamStart?.()
      resolveStreamStart = null
    },
    consumePendingResponse: vi.fn(),
    deferFallbackPlayback() {
      deferFallbackPlayback = true
    },
    deferStreamStart() {
      deferStreamStart = true
    },
    finishSpeech(outcome: 'done' | 'fallback') {
      resolveSpeech?.(outcome)
    },
    finishFallbackPlayback() {
      resolveFallbackPlayback?.(true)
      resolveFallbackPlayback = null
    },
    handle,
    playSpeechText,
    resetSpeechMocks() {
      deferFallbackPlayback = false
      deferStreamStart = false
      resolveFallbackPlayback = null
      resolveStreamStart = null
      resolveSpeech = null
      streamAvailable = true
    },
    startSpeechStream: vi.fn(async () => {
      if (deferStreamStart) {
        await new Promise<void>(resolve => {
          resolveStreamStart = resolve
        })
      }

      if (!streamAvailable) {
        return null
      }

      const current = $voicePlayback.get()
      $voicePlayback.set({ ...current, sequence: current.sequence + 1, status: 'preparing' })

      return {
        append: vi.fn(),
        done: new Promise<'done' | 'fallback'>(resolve => {
          resolveSpeech = resolve
        }),
        finish: vi.fn()
      }
    }),
    stopVoicePlayback,
    triggerSilence() {
      onSilence?.()
    },
    useFallbackSpeech() {
      streamAvailable = false
    }
  }
})

vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({ handle: mocks.handle, levelStore: { get: () => 0, listen: () => () => {}, set: () => {} } })
}))

vi.mock('@/lib/voice-barge-in', () => ({
  monitorSpeechDuringPlayback: mocks.bargeMonitor
}))

vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: mocks.playSpeechText,
  startSpeechStream: mocks.startSpeechStream,
  stopVoicePlayback: mocks.stopVoicePlayback
}))

vi.mock('@/lib/thinking-sound', () => ({
  startThinkingSound: vi.fn(),
  stopThinkingSound: vi.fn()
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      notifications: {
        voice: {
          configureSpeechToText: '',
          couldNotStartSession: '',
          microphoneFailed: '',
          playbackFailed: '',
          transcriptionFailed: '',
          unavailable: ''
        }
      }
    }
  })
}))

function renderRearmConversation(responseId: string, responseText: string) {
  let response: null | { id: string; pending: boolean; text: string } = null

  return renderHook(
    ({ enabled }) =>
      useVoiceConversation({
        busy: false,
        consumePendingResponse: mocks.consumePendingResponse,
        enabled,
        onSubmit: async () => {
          response = { id: responseId, pending: false, text: responseText }
        },
        onTranscribeAudio: async () => 'Hello',
        pendingResponse: () => response
      }),
    { initialProps: { enabled: false } }
  )
}

function renderIncrementalFallbackConversation() {
  let response: null | { id: string; pending: boolean; text: string } = null
  const pendingResponse = vi.fn(() => response)

  const hook = renderHook(
    ({ enabled }) =>
      useVoiceConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled,
        onSubmit: async () => {
          response = { id: 'reply-edge', pending: true, text: 'The first sentence is ready. ' }
        },
        onTranscribeAudio: async () => 'Hello',
        pendingResponse
      }),
    { initialProps: { enabled: false } }
  )

  return {
    pendingResponse,
    finishResponse() {
      response = {
        id: 'reply-edge',
        pending: false,
        text: 'The first sentence is ready. The second sentence is ready.'
      }
    },
    hook
  }
}

async function beginReply(hook: ReturnType<typeof renderRearmConversation>) {
  hook.rerender({ enabled: true })
  await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(1))

  await act(async () => {
    mocks.triggerSilence()
  })
}

describe('useVoiceConversation playback rearm', () => {
  beforeEach(() => {
    // These tests exercise the TTS playback paths, which the read-aloud
    // toggle gates in useVoiceConversation (#44263); opt in like the app
    // does when replies are spoken.
    $autoSpeakReplies.set(true)
  })

  afterEach(() => {
    $autoSpeakReplies.set(false)
    cleanup()
    vi.clearAllMocks()
    mocks.resetSpeechMocks()
    $voicePlayback.set({
      audioElement: null,
      messageId: null,
      sequence: 0,
      sessionId: null,
      source: null,
      status: 'idle'
    })
  })

  it('re-arms the microphone after normal streaming playback completes', async () => {
    $voicePlayback.set({
      audioElement: null,
      messageId: null,
      sequence: 7,
      sessionId: null,
      source: null,
      status: 'idle'
    })
    const hook = renderRearmConversation('reply-1', 'Hello back')

    await beginReply(hook)
    await waitFor(() => expect(mocks.startSpeechStream).toHaveBeenCalled())
    expect($voicePlayback.get().sequence).toBeGreaterThan(7)

    await act(async () => {
      mocks.finishSpeech('done')
    })

    await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(2))
    // status flips to 'listening' only after start() resolves — poll for it.
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
  })

  it('unmuting while the reply is still being spoken re-arms the interruption listener', async () => {
    const hook = renderRearmConversation('reply-unmute', 'A long reply that is still playing')

    await beginReply(hook)
    await waitFor(() => expect(mocks.startSpeechStream).toHaveBeenCalled())
    await waitFor(() => expect(hook.result.current.status).toBe('speaking'))

    act(() => {
      hook.result.current.toggleMute()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('idle'))
    const armed = mocks.bargeMonitor.mock.calls.length

    // The turn is no longer busy and its speech session is still playing (done stays pending).
    act(() => {
      hook.result.current.toggleMute()
    })

    await waitFor(() => expect(mocks.bargeMonitor.mock.calls.length).toBe(armed + 1))
    expect(hook.result.current.status).toBe('speaking')
  })

  it('honors Stop while streaming playback is still preparing', async () => {
    mocks.deferStreamStart()
    const hook = renderRearmConversation('reply-preparing', 'Do not play this')

    await beginReply(hook)
    await waitFor(() => expect(mocks.startSpeechStream).toHaveBeenCalled())

    mocks.stopVoicePlayback()
    await act(async () => {
      mocks.continueStreamStart()
    })

    // The reply is silenced, but the conversation stays live and re-listens.
    await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(2))
    expect(mocks.stopVoicePlayback).toHaveBeenCalledTimes(2)
    // The interrupted reply is consumed: handleTurn's pre-submit consume
    // (main) plus the settle-time consume this PR adds.
    expect(mocks.consumePendingResponse).toHaveBeenCalledTimes(3)
    expect(hook.result.current.status).toBe('listening')
  })

  it('does not start fallback playback after Stop during stream discovery', async () => {
    mocks.deferStreamStart()
    mocks.useFallbackSpeech()
    const hook = renderRearmConversation('reply-no-stream', 'Do not fall back')

    await beginReply(hook)
    await waitFor(() => expect(mocks.startSpeechStream).toHaveBeenCalled())

    mocks.stopVoicePlayback()
    await act(async () => {
      mocks.continueStreamStart()
    })

    // No fallback playback, but the loop re-arms the mic instead of wedging.
    await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(2))
    expect(mocks.playSpeechText).not.toHaveBeenCalled()
    // The interrupted reply is consumed: handleTurn's pre-submit consume
    // (main) plus the settle-time consume this PR adds.
    expect(mocks.consumePendingResponse).toHaveBeenCalledTimes(3)
    expect(hook.result.current.status).toBe('listening')
  })

  it('re-arms and consumes the pending response after an external Stop during streaming playback', async () => {
    const hook = renderRearmConversation('reply-stopped', 'Playing now')

    await beginReply(hook)
    await waitFor(() => expect(mocks.startSpeechStream).toHaveBeenCalled())

    mocks.stopVoicePlayback()
    await act(async () => {
      mocks.finishSpeech('done')
    })

    await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(2))
    // The interrupted reply is consumed: handleTurn's pre-submit consume
    // (main) plus the settle-time consume this PR adds.
    expect(mocks.consumePendingResponse).toHaveBeenCalledTimes(3)
    expect(hook.result.current.status).toBe('listening')
  })

  it('re-arms the microphone after normal fallback playback completes', async () => {
    mocks.useFallbackSpeech()
    const hook = renderRearmConversation('reply-fallback', 'Fallback reply')

    await beginReply(hook)

    await waitFor(() =>
      expect(mocks.playSpeechText).toHaveBeenCalledWith(
        'Fallback reply',
        expect.objectContaining({
          source: 'voice-conversation',
          syncOnly: true
        })
      )
    )
    await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(2))
    // status flips to 'listening' only after start() resolves — poll for it.
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
  })

  it('speaks completed fallback sentences before the response finishes', async () => {
    mocks.useFallbackSpeech()
    const { finishResponse, hook } = renderIncrementalFallbackConversation()

    await beginReply(hook)

    await waitFor(() =>
      expect(mocks.playSpeechText).toHaveBeenCalledWith(
        'The first sentence is ready.',
        expect.objectContaining({
          source: 'voice-conversation',
          syncOnly: true
        })
      )
    )
    expect(mocks.handle.start).toHaveBeenCalledTimes(1)

    finishResponse()

    await waitFor(() =>
      expect(mocks.playSpeechText).toHaveBeenCalledWith(
        'The second sentence is ready.',
        expect.objectContaining({
          source: 'voice-conversation',
          syncOnly: true
        })
      )
    )
    await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(2))
    // status flips to 'listening' only after start() resolves — poll for it.
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
  })

  it('stops polling the pending fallback reply once the hook unmounts', async () => {
    mocks.useFallbackSpeech()
    mocks.deferFallbackPlayback()
    const { hook, pendingResponse } = renderIncrementalFallbackConversation()

    await beginReply(hook)
    await waitFor(() => expect(mocks.playSpeechText).toHaveBeenCalledTimes(1))

    hook.unmount()
    const pollsAtUnmount = pendingResponse.mock.calls.length
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 400))
    })

    expect(pendingResponse.mock.calls.length).toBe(pollsAtUnmount)
  })

  it('does not play the next fallback sentence after Stop, and re-arms the mic', async () => {
    mocks.useFallbackSpeech()
    mocks.deferFallbackPlayback()
    const { finishResponse, hook } = renderIncrementalFallbackConversation()

    await beginReply(hook)
    await waitFor(() => expect(mocks.playSpeechText).toHaveBeenCalledTimes(1))
    finishResponse()

    mocks.stopVoicePlayback()
    await act(async () => {
      mocks.finishFallbackPlayback()
    })

    // Stop silences the reply, not the conversation (#108301): the next
    // fallback sentence must not play, but the mic re-arms and listens.
    await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    expect(mocks.playSpeechText).toHaveBeenCalledTimes(1)
  })

  it('speaks a sealed interim bubble while a tool is still running', async () => {
    mocks.useFallbackSpeech()

    let releaseSubmit: () => void = () => {}
    let response: null | { id: string; pending: boolean; text: string } = null

    const hook = renderHook(
      ({ busy, enabled }) =>
        useVoiceConversation({
          busy,
          consumePendingResponse: vi.fn(),
          enabled,
          onSubmit: async () => {
            await new Promise<void>(resolve => {
              releaseSubmit = resolve
            })
            // Interim bubble sealed (trimmed, no trailing space); tool running.
            response = { id: 'reply-edge', pending: false, text: 'I will check the file for you now.' }
          },
          onTranscribeAudio: async () => 'Hello',
          pendingResponse: () => response
        }),
      { initialProps: { busy: false, enabled: false } }
    )

    hook.rerender({ busy: false, enabled: true })
    await waitFor(() => expect(mocks.handle.start).toHaveBeenCalledTimes(1))
    await act(async () => {
      mocks.triggerSilence()
    })
    hook.rerender({ busy: true, enabled: true })
    await act(async () => {
      releaseSubmit()
    })

    await waitFor(() =>
      expect(mocks.playSpeechText).toHaveBeenCalledWith(
        'I will check the file for you now.',
        expect.objectContaining({
          source: 'voice-conversation',
          syncOnly: true
        })
      )
    )
    expect(mocks.handle.start).toHaveBeenCalledTimes(1)
  })
})
