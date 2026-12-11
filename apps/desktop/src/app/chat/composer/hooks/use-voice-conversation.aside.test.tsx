// Speaking to chained Voice Chat while a turn runs: a side question or "how's it going?" joins that
// turn (it answers briefly and keeps working), a cancel phrase still interrupts it.
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $autoSpeakReplies } from '@/store/voice-prefs'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

interface BargeHandlers {
  onSpeech: (duringPlayback: boolean) => void
  onUtterance: (audio: Blob | null) => void
}

const mocks = vi.hoisted(() => ({
  barge: [] as BargeHandlers[],
  playSpeechText: vi.fn(async (_text: string, _options: unknown) => true)
}))

vi.mock('@/lib/voice-barge-in', () => ({
  monitorSpeechDuringPlayback: (handlers: BargeHandlers) => {
    mocks.barge.push(handlers)

    return vi.fn()
  }
}))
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
        voice: {
          ackCode: 'Working on it.',
          ackDefault: 'One moment.',
          ackWeb: 'Checking that now.',
          progressCode: 'Running a command.',
          progressDefault: 'Still working on it.',
          progressRead: 'Reading that page.',
          progressSearch: 'Searching the web.'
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

/** A chained turn running Hermes' research ("busy"), with its mid-turn speech monitor armed. */
async function runningTurn(said: string) {
  const heard = ['Find the top three stories on Hacker News.', said]
  const onAside = vi.fn(async (_text: string) => true)
  const onInterrupt = vi.fn()
  const onSubmit = vi.fn(async () => hook.rerender({ busy: true }))

  const hook = renderHook(
    ({ busy }) =>
      useVoiceConversation({
        busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onAside,
        onInterrupt,
        onSubmit,
        onTranscribeAudio: async () => heard.shift() ?? '',
        pendingResponse: () => null
      }),
    { initialProps: { busy: false } }
  )

  await act(async () => {
    await hook.result.current.start()
  })
  await waitFor(() => expect(hook.result.current.status).toBe('listening'))
  micHandle.stop.mockResolvedValueOnce({ audio: new Blob(['q']), durationMs: 900, heardSpeech: true })
  await act(async () => {
    hook.result.current.stopTurn()
  })
  await waitFor(() => expect(mocks.barge).toHaveLength(1))
  const acks = mocks.playSpeechText.mock.calls.length

  // The user talks while Hermes works.
  await act(async () => {
    mocks.barge[0].onSpeech(false)
    mocks.barge[0].onUtterance(new Blob(['a']))
  })

  return { acks, hook, onAside, onInterrupt, onSubmit }
}

beforeEach(() => {
  $autoSpeakReplies.set(true)
  vi.clearAllMocks()
  mocks.barge.length = 0
})

afterEach(() => {
  $autoSpeakReplies.set(false)
  cleanup()
})

describe('chained Voice Chat: speech while a turn runs', () => {
  it('a side question joins the running turn instead of interrupting it, with no new acknowledgement', async () => {
    const { acks, hook, onAside, onInterrupt, onSubmit } = await runningTurn(
      "While you're on that, what's twelve squared?"
    )

    await waitFor(() => expect(onAside).toHaveBeenCalledWith("While you're on that, what's twelve squared?"))
    expect(onInterrupt).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenCalledOnce()
    expect(hook.result.current.status).toBe('thinking')
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 1_000))
    })
    expect(mocks.playSpeechText.mock.calls.slice(acks).map(([text]) => text)).not.toContain('One moment.')
  })

  it('"cancel that" still interrupts the running turn', async () => {
    const { onAside, onInterrupt } = await runningTurn('Cancel that.')

    await waitFor(() => expect(onInterrupt).toHaveBeenCalledOnce())
    expect(onAside).not.toHaveBeenCalled()
  })

  it('hanging up mid-task leaves the turn running: it finishes in the chat', async () => {
    const heard = ['Research the full history of the espresso machine and write me a report.']
    const onInterrupt = vi.fn()

    const hook = renderHook(
      ({ busy }) =>
        useVoiceConversation({
          busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          onInterrupt,
          onSubmit: vi.fn(async () => hook.rerender({ busy: true })),
          onTranscribeAudio: async () => heard.shift() ?? '',
          pendingResponse: () => null
        }),
      { initialProps: { busy: false } }
    )

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    micHandle.stop.mockResolvedValueOnce({ audio: new Blob(['q']), durationMs: 900, heardSpeech: true })
    await act(async () => {
      hook.result.current.stopTurn()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('thinking'))

    await act(async () => {
      await hook.result.current.end()
    })

    expect(onInterrupt).not.toHaveBeenCalled()
    expect(hook.result.current.status).toBe('idle')
  })
})
