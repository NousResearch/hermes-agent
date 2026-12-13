// A reply re-keyed by the post-turn hydrate (live `assistant-stream-*` row → its durable id) is still
// the reply the loop is about to speak. A short answer can land and be re-keyed while the spoken
// acknowledgement still plays, before the reply's speech has fed a word; it must still be heard.
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $autoSpeakReplies } from '@/store/voice-prefs'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

interface FakeSession {
  append: (text: string) => void
  done: Promise<'done' | 'fallback'>
  finish: () => void
  flush: () => void
}

const mocks = vi.hoisted(() => ({
  ackPlaying: null as null | (() => void),
  heard: [] as string[],
  playSpeechText: vi.fn(async (_text: string, _options: unknown) => true),
  streamed: true
}))

/** A speech stream that "says" what it was fed and finishes when told to. */
function fakeSession(): FakeSession {
  let said = ''
  let end: (outcome: 'done') => void = () => undefined
  const done = new Promise<'done'>(resolve => (end = resolve))

  return {
    append: text => {
      said += text
    },
    done,
    finish: () => {
      if (said.trim()) {
        mocks.heard.push(said.trim())
      }

      end('done')
    },
    flush: () => undefined
  }
}

vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => vi.fn() }))
vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: mocks.playSpeechText,
  startSpeechStream: vi.fn(async () => (mocks.streamed ? fakeSession() : null)),
  stopVoicePlayback: vi.fn(),
  takeVoicePlaybackInterrupted: vi.fn(() => false)
}))
vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      notifications: {
        voice: {
          ackCode: 'Working on it.',
          ackDefault: 'One moment.',
          ackSteer: 'Got it.',
          ackWeb: 'Checking that now.'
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

interface Reply {
  id: string
  pending: boolean
  text: string
}

/** The thread as the composer sees it: one reply per turn, the spoken anchor on the last one consumed. */
function thread() {
  const replies: Reply[] = []
  let spokenId: null | string = null

  return {
    consume: () => {
      spokenId = replies.at(-1)?.id ?? spokenId
    },
    pending: (): null | Reply => {
      const last = replies.at(-1)

      return last && last.id !== spokenId ? last : null
    },
    replies
  }
}

/** Every line the user heard: whole-text playback and the streamed reply. */
const heard = () => [...mocks.playSpeechText.mock.calls.map(([text]) => text), ...mocks.heard]

beforeEach(() => {
  $autoSpeakReplies.set(true)
  vi.clearAllMocks()
  mocks.heard.length = 0
  mocks.ackPlaying = null
  mocks.playSpeechText.mockImplementation(async (text: string) => {
    if (text === 'One moment.') {
      await new Promise<void>(resolve => (mocks.ackPlaying = resolve))
      mocks.ackPlaying = null
    }

    return true
  })
})

afterEach(() => {
  $autoSpeakReplies.set(false)
  cleanup()
})

describe('chained Voice Chat: a reply re-keyed before its speech starts', () => {
  it.each([
    ['streamed speech', true],
    ['sentence fallback', false]
  ])('a quick answer that lands while "One moment." plays is spoken (%s)', async (_label, streamed) => {
    mocks.streamed = streamed
    const chat = thread()
    let setBusy: (busy: boolean) => void = () => undefined

    const hook = renderHook(
      ({ busy }) =>
        useVoiceConversation({
          busy,
          consumePendingResponse: chat.consume,
          enabled: true,
          onSubmit: vi.fn(async () => setBusy(true)),
          onTranscribeAudio: async () => 'What have you found so far?',
          pendingResponse: chat.pending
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
    await waitFor(() => expect(mocks.ackPlaying).not.toBeNull())

    // The answer streams in, completes, and the hydrate re-keys its row, all under the ack.
    const text = 'I found that the discount treated percentages as multipliers; all three tests now pass.'
    chat.replies.push({ id: 'assistant-stream-7', pending: true, text })
    setBusy(true)
    chat.replies[0] = { id: 'assistant-stream-7', pending: false, text }
    setBusy(false)
    chat.replies[0] = { id: '869', pending: false, text }
    setBusy(false)

    await act(async () => {
      mocks.ackPlaying?.()
    })

    await waitFor(() => expect(heard()).toContain(text))
    expect(heard()).toEqual(['One moment.', text])
  })
})
