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
          ackSteer: 'Got it.',
          ackWeb: 'Checking that now.',
          progressCode: 'Still on it, working through the details now.',
          progressCodeLater: 'Still working, putting it all together.',
          progressDefault: 'Still working on it.',
          progressDefaultLater: 'Still on it, this one takes a little while.',
          progressRead: 'Still researching, reading through the details now.',
          progressReadLater: 'Still reading, pulling out what matters.',
          progressSearch: 'Still researching, looking through sources now.',
          progressSearchLater: 'Still researching, comparing what I found.'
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
  it('a side question joins the running turn instead of interrupting it, confirmed with a short "Got it."', async () => {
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
    const said = mocks.playSpeechText.mock.calls.slice(acks).map(([text]) => text)
    expect(said).not.toContain('One moment.')
    expect(said).toEqual(['Got it.'])
  })

  it('"cancel that" still interrupts the running turn', async () => {
    const { onAside, onInterrupt } = await runningTurn('Cancel that.')

    await waitFor(() => expect(onInterrupt).toHaveBeenCalledOnce())
    expect(onAside).not.toHaveBeenCalled()
  })

  it('hanging up mid-task leaves the turn running: it finishes in the chat', async () => {
    const heard = ['Research the full history of the espresso machine and write me a report.']
    const onInterrupt = vi.fn()

    let markBusy: () => void = () => undefined
    const hook = renderHook(
      ({ busy }) =>
        useVoiceConversation({
          busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          onInterrupt,
          onSubmit: vi.fn(async () => markBusy()),
          onTranscribeAudio: async () => heard.shift() ?? '',
          pendingResponse: () => null
        }),
      { initialProps: { busy: false } }
    )
    markBusy = () => hook.rerender({ busy: true })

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

  it('a spoken "yes" answers the approval the turn is blocked on, once, and is not handed to the task', async () => {
    const prompt = {
      choices: [],
      key: 'approval:a1',
      kind: 'approval' as const,
      question: 'run rm -rf build',
      sessionId: 's1'
    }
    let pending: null | typeof prompt = null
    const answer = vi.fn(async () => {
      pending = null

      return true
    })
    const heard = ['Clean the build folder.', 'Yes, go ahead.']
    const onAside = vi.fn(async () => true)
    const onInterrupt = vi.fn()

    let markBusy: () => void = () => undefined
    const hook = renderHook(
      ({ busy }) =>
        useVoiceConversation({
          busy,
          consumePendingResponse: vi.fn(),
          enabled: true,
          onAside,
          onInterrupt,
          onSubmit: vi.fn(async () => markBusy()),
          onTranscribeAudio: async () => heard.shift() ?? '',
          pendingResponse: () => null,
          voicePrompts: { answer, pending: () => pending, speech: p => `Hermes wants to ${p.question}. Say yes or no.` }
        }),
      { initialProps: { busy: false } }
    )
    markBusy = () => hook.rerender({ busy: true })

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    micHandle.stop.mockResolvedValueOnce({ audio: new Blob(['q']), durationMs: 900, heardSpeech: true })
    await act(async () => {
      hook.result.current.stopTurn()
    })
    await waitFor(() => expect(mocks.barge).toHaveLength(1))

    pending = prompt
    await waitFor(() =>
      expect(mocks.playSpeechText.mock.calls.map(([text]) => text)).toContain(
        'Hermes wants to run rm -rf build. Say yes or no.'
      )
    )
    await act(async () => {
      mocks.barge[0].onSpeech(false)
      mocks.barge[0].onUtterance(new Blob(['a']))
    })

    await waitFor(() => expect(answer).toHaveBeenCalledOnce())
    expect(answer).toHaveBeenCalledWith(prompt, 'Yes, go ahead.')
    expect(onAside).not.toHaveBeenCalled()
    expect(onInterrupt).not.toHaveBeenCalled()
  })
})
