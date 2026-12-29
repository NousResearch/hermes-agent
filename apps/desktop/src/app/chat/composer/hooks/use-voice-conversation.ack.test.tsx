// The chained voice loop acknowledges tool work out loud before any reply exists, once, and
// never when the model already said something; thinking blips never follow a spoken ack.
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voiceAcks } from '@/lib/voice-acks'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

const mocks = vi.hoisted(() => ({
  playSpeechText: vi.fn(async (_text: string, _options: unknown) => true),
  startThinkingSound: vi.fn(),
  stopThinkingSound: vi.fn()
}))

vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => vi.fn() }))
vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: mocks.playSpeechText,
  startSpeechStream: vi.fn(async () => null),
  stopVoicePlayback: vi.fn(),
  takeVoicePlaybackInterrupted: vi.fn(() => false)
}))
vi.mock('@/lib/thinking-sound', () => ({
  startThinkingSound: mocks.startThinkingSound,
  stopThinkingSound: mocks.stopThinkingSound
}))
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

let tool: null | string
let reply: null | { id: string; pending: boolean; text: string }

async function thinkingTurn() {
  let setBusy: (busy: boolean) => void = () => undefined

  const hook = renderHook(
    ({ busy }) =>
      useVoiceConversation({
        activeToolLabel: () => tool,
        busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onSubmit: vi.fn(async () => setBusy(true)),
        onTranscribeAudio: async () => "what's the weather in Lisbon",
        pendingResponse: () => reply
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

  return hook
}

const ackCalls = () => mocks.playSpeechText.mock.calls.map(([text]) => text)

beforeEach(() => {
  $autoSpeakReplies.set(true)
  vi.clearAllMocks()
  tool = null
  reply = null
})

afterEach(() => {
  $autoSpeakReplies.set(false)
  $voiceAcks.set(undefined)
  cleanup()
})

describe('useVoiceConversation spoken acknowledgement', () => {
  it('says a short line once when a tool starts before any reply text', async () => {
    await thinkingTurn()
    tool = 'web_search'

    await waitFor(() => expect(ackCalls()).toEqual(['Checking that now.']))
    // Another tool and more waiting in the same turn: still one line, and no blips after it.
    tool = 'web_extract'
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 1_500))
    })
    expect(ackCalls()).toEqual(['Checking that now.'])
    expect(mocks.startThinkingSound).not.toHaveBeenCalled()
  })

  it('speaks the line configured in voice.acks instead of the localized copy', async () => {
    await thinkingTurn()
    // The config lands with the call's voice-config fetch, after start() reset the atom.
    $voiceAcks.set({ lines: { ack_web: ['Right, looking that up.'] } })
    tool = 'web_search'

    await waitFor(() => expect(ackCalls()).toEqual(['Right, looking that up.']))
  })

  it('stays quiet when the model already produced text', async () => {
    await thinkingTurn()
    reply = { id: 'reply-1', pending: true, text: 'Checking the forecast for Lisbon now.' }
    tool = 'web_search'

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 1_500))
    })
    expect(ackCalls()).not.toContain('Checking that now.')
    expect(ackCalls()).not.toContain('One moment.')
  })
})
