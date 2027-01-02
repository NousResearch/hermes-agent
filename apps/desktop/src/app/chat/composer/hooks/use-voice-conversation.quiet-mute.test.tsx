import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'

import type { MicRecorderOptions } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

// Mute turns off the microphone, not the call: a call the wake phrase started (quiet limit) is not
// ended while it is muted, and after unmute nobody has to speak sooner than in a new call.

const mocks = vi.hoisted(() => ({
  finishReply: null as null | ((outcome: 'done') => void),
  heardSpeech: false,
  now: 1_000_000,
  start: vi.fn(async (_options: MicRecorderOptions) => undefined)
}))

vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({
    handle: {
      cancel: vi.fn(),
      start: mocks.start,
      stop: async () => ({ audio: new Blob(['voice']), durationMs: 1_000, heardSpeech: mocks.heardSpeech })
    },
    levelStore: { get: () => 0, listen: () => () => {}, set: () => {} }
  })
}))

vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => () => undefined }))

vi.mock('@/lib/voice-playback', () => ({
  isVoiceReplyAudible: () => false,
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: async () => true,
  silenceVoicePlayback: vi.fn(),
  startSpeechStream: async () => ({
    append: vi.fn(),
    done: new Promise(resolve => {
      mocks.finishReply = resolve
    }),
    finish: vi.fn()
  }),
  stopVoicePlayback: vi.fn(),
  takeVoicePlaybackInterrupted: vi.fn()
}))

vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

beforeEach(() => {
  vi.spyOn(Date, 'now').mockImplementation(() => mocks.now)
  mocks.finishReply = null
  mocks.heardSpeech = false
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  mocks.start.mockClear()
  $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
})

const takes = () => mocks.start.mock.calls.length
const listening = (count: number) => waitFor(() => expect(takes()).toBe(count))

async function closeTake(ms: number) {
  mocks.now += ms
  await act(async () => mocks.start.mock.lastCall?.[0].onSilence?.())
}

/** From take `first` on nobody speaks: the call ends 30 seconds after that take opened, not sooner. */
async function endsAfterAWholeLimit(first: number, onQuietEnd: () => void) {
  for (const [at, ms] of [12_000, 12_000, 6_000].entries()) {
    await listening(first + at)
    expect(mocks.start.mock.lastCall?.[0].idleSilenceMs).toBe(ms)
    expect(onQuietEnd).not.toHaveBeenCalled()
    await closeTake(ms)
  }

  expect(onQuietEnd).toHaveBeenCalledTimes(1)
}

function wakeCall() {
  const onQuietEnd = vi.fn()
  // A sent message makes Hermes busy, as in the app.
  const onSubmit = vi.fn(async (_text: string) => hook.rerender({ busy: true }))
  const state = { reply: null as null | { id: string; pending: boolean; text: string } }

  const hook = renderHook(
    ({ busy }: { busy: boolean }) =>
      useVoiceConversation({
        busy,
        consumePendingResponse: () => {
          state.reply = null
        },
        enabled: true,
        onQuietEnd: () => onQuietEnd(),
        onSubmit,
        onTranscribeAudio: async () => 'Plan my trip to Porto.',
        pendingResponse: () => state.reply,
        quietLimitMs: 30_000
      }),
    { initialProps: { busy: false } }
  )

  const toggleMute = () => act(async () => hook.result.current.toggleMute())

  return { hook, onQuietEnd, onSubmit, state, toggleMute }
}

it('Mute pressed as the limit runs out keeps the call, and Unmute gives the whole limit again', async () => {
  const call = wakeCall()
  await act(async () => call.hook.result.current.start())
  await listening(1)
  await closeTake(12_000)
  await listening(2)
  await closeTake(12_000)
  await listening(3)

  // Mute closes the open take, 30 seconds after anyone spoke.
  mocks.now += 6_000
  await call.toggleMute()
  await waitFor(() => expect(call.hook.result.current.status).toBe('idle'))
  // A typed turn comes and goes meanwhile.
  call.hook.rerender({ busy: true })
  mocks.now += 40_000
  call.hook.rerender({ busy: false })
  mocks.now += 40_000
  expect(call.onQuietEnd).not.toHaveBeenCalled()
  expect(takes()).toBe(3)

  await call.toggleMute()
  await endsAfterAWholeLimit(4, call.onQuietEnd)
})

it('a question muted right after it is answered aloud, and the count starts at Unmute', async () => {
  const call = wakeCall()
  await act(async () => call.hook.result.current.start())
  await listening(1)
  await closeTake(12_000)
  await listening(2)

  mocks.now += 12_000
  mocks.heardSpeech = true
  await call.toggleMute()
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledWith('Plan my trip to Porto.'))
  mocks.heardSpeech = false
  call.state.reply = { id: 'reply-1', pending: false, text: 'Start at the river.' }
  call.hook.rerender({ busy: false })
  await waitFor(() => expect(mocks.finishReply).not.toBeNull())
  expect(call.hook.result.current).toMatchObject({ muted: true, status: 'speaking' })

  mocks.now += 60_000
  await act(async () => mocks.finishReply?.('done'))
  mocks.now += 60_000
  await waitFor(() => expect(call.hook.result.current.status).toBe('idle'))
  expect(call.onQuietEnd).not.toHaveBeenCalled()
  expect(takes()).toBe(2)

  await call.toggleMute()
  await endsAfterAWholeLimit(3, call.onQuietEnd)
})
