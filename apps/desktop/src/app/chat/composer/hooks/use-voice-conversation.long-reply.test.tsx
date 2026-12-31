// A long chained reply is spoken up to its cut (the intro and first item of a list), then the
// localized pointer to the chat; the rest is never read aloud.
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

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
        voice: {
          ackCode: 'Working on it.',
          ackDefault: 'One moment.',
          ackWeb: 'Checking that now.',
          fullAnswerInChat: 'The full answer is in the chat.'
        }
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

const spoken = () => mocks.playSpeechText.mock.calls.map(([text]) => text).join(' ')

beforeEach(() => {
  $autoSpeakReplies.set(true)
  vi.clearAllMocks()
  tool = null
  reply = null
})

afterEach(() => {
  $autoSpeakReplies.set(false)
  cleanup()
})

describe('useVoiceConversation long replies', () => {
  it('speaks a list answer as its intro and first item, then points to the chat', async () => {
    const hook = await thinkingTurn()
    reply = {
      id: 'reply-1',
      pending: false,
      text: [
        'I compared the five tents you asked about.',
        '1. REI Half Dome at 229 dollars, the best value.',
        '2. Big Agnes Copper Spur at 449 dollars.',
        '3. Nemo Dagger at 399 dollars.'
      ].join('\n')
    }
    hook.rerender({ busy: false })

    await waitFor(() => expect(spoken()).toContain('The full answer is in the chat.'))
    expect(spoken()).toContain('REI Half Dome at 229 dollars')
    expect(spoken()).not.toContain('Big Agnes')
  })

  it('a cut answer that asks the user to pick still ends on its question', async () => {
    const hook = await thinkingTurn()
    // A long live-shaped reply whose cut falls before its question: the call then sat silent.
    reply = {
      id: 'reply-1',
      pending: false,
      text: 'Three good downtown Austin options for Saturday dinner are:\n\nHestia — contemporary American, live-fire cooking; a standout choice for an elevated, chef-driven experience.\n\nLa Condesa — upscale Mexican; lively, creative food in the heart of downtown, with dinner reservations available nightly.\n\nRoaring Fork — wood-fired American and Southwestern cuisine; a warm, polished spot known for bold flavors and an energetic atmosphere. All three are busy on Saturdays, so book early, and each has a bar that takes walk-ins if the dining room is full. Hestia is the priciest of the three, La Condesa the liveliest, and Roaring Fork the easiest for a big group.\n\nWhich one would you like to choose?'
    }
    hook.rerender({ busy: false })

    await waitFor(() => expect(spoken()).toContain('The full answer is in the chat.'))
    expect(spoken()).toContain('Roaring Fork')
    expect(spoken().trimEnd().endsWith('The full answer is in the chat. Which one would you like to choose?')).toBe(
      true
    )
  })
})
