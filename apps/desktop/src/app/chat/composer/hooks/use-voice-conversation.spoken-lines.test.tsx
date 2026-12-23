// The chained voice loop's spoken lines (the acknowledgement here) go to the chat's captions only:
// the line is handed on once its audio starts, and the turn the user asked for is the only thing
// that ever reaches the submit path.
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $autoSpeakReplies } from '@/store/voice-prefs'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

const mocks = vi.hoisted(() => ({
  playSpeechText: vi.fn(async (_text: string, options: { onFirstAudio?: () => void }) => {
    options.onFirstAudio?.()

    return true
  })
}))

vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => vi.fn() }))
vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: mocks.playSpeechText,
  startSpeechStream: vi.fn(async () => null),
  stopVoicePlayback: vi.fn(),
  takeVoicePlaybackInterrupted: vi.fn(() => false)
}))
vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      notifications: {
        voice: { ackCode: 'Working on it.', ackDefault: 'One moment.', ackWeb: 'Checking that now.' }
      }
    }
  })
}))

const micHandle = {
  cancel: vi.fn(),
  start: vi.fn(async () => undefined),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => null)
}

vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({ handle: micHandle, levelStore: { get: () => 0, listen: () => () => undefined } })
}))

beforeEach(() => {
  $autoSpeakReplies.set(true)
  vi.clearAllMocks()
})

afterEach(() => {
  $autoSpeakReplies.set(false)
  cleanup()
})

describe('useVoiceConversation spoken lines', () => {
  it('shows the acknowledgement it said, and submits only what the user said', async () => {
    let setBusy: (busy: boolean) => void = () => undefined
    // Where the line is shown is bound when the voice starts it, then handed the line on audio.
    const show = vi.fn()
    const beginSpokenLine = vi.fn(() => show)
    const onSubmit = vi.fn(async () => setBusy(true))
    const onAside = vi.fn(async () => true)
    let tool: null | string = null

    const hook = renderHook(
      ({ busy }) =>
        useVoiceConversation({
          activeToolLabel: () => tool,
          busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          onAside,
          beginSpokenLine,
          onSubmit,
          onTranscribeAudio: async () => "what's the weather in Lisbon",
          pendingResponse: () => null
        }),
      { initialProps: { busy: false } }
    )

    setBusy = busy => hook.rerender({ busy })

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    micHandle.stop.mockResolvedValueOnce({ audio: new Blob(['q']), durationMs: 900, heardSpeech: true })
    await act(async () => {
      hook.result.current.stopTurn()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('thinking'))

    tool = 'web_search'
    await waitFor(() => expect(show).toHaveBeenCalledWith('Checking that now.'))
    expect(beginSpokenLine).toHaveBeenCalledTimes(1)

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit).toHaveBeenCalledWith("what's the weather in Lisbon")
    expect(onAside).not.toHaveBeenCalled()
  })
})
