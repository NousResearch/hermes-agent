import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $voicePlayback } from '@/store/voice-playback'

import { useVoiceConversation } from './use-voice-conversation'

// A call with a quiet limit (one the wake phrase started) ends itself once nobody has spoken for
// that long; a call without one (the call button) listens until it is ended (#159337).

const QUIET_LIMIT_MS = 30_000

interface TakeOptions {
  idleSilenceMs?: number
  onSilence: () => void
}

interface BargeCallbacks {
  onSpeech: (duringPlayback: boolean) => void
  onUtterance: (audio: Blob | null) => void
}

const mocks = vi.hoisted(() => {
  const state = {
    heardSpeech: false,
    now: 1_000_000,
    onSilence: null as null | (() => void),
    resolveSpeech: null as null | ((outcome: 'done' | 'fallback') => void),
    transcribeFails: false,
    transcript: ''
  }

  return {
    bargeMonitor: vi.fn((_callbacks: BargeCallbacks) => vi.fn()),
    handle: {
      cancel: vi.fn(),
      start: vi.fn(async (options: TakeOptions) => {
        state.onSilence = options.onSilence
      }),
      stop: vi.fn(async () => ({
        audio: new Blob(['voice'], { type: 'audio/webm' }),
        durationMs: 1_000,
        heardSpeech: state.heardSpeech
      }))
    },
    startSpeechStream: vi.fn(async () => ({
      append: vi.fn(),
      done: new Promise<'done' | 'fallback'>(resolve => {
        state.resolveSpeech = resolve
      }),
      finish: vi.fn()
    })),
    state
  }
})

vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({ handle: mocks.handle, levelStore: { get: () => 0, listen: () => () => {}, set: () => {} } })
}))

vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: mocks.bargeMonitor }))

vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: vi.fn(async () => true),
  startSpeechStream: mocks.startSpeechStream,
  stopVoicePlayback: vi.fn()
}))

vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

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

interface CallProps {
  busy: boolean
  enabled: boolean
  /** The call's quiet limit when it differs from the one the hook was mounted with. */
  limitMs?: null | number
}

function renderCall(quietLimitMs: null | number) {
  const onQuietEnd = vi.fn()
  let response: null | { id: string; pending: boolean; text: string } = null

  const hook = renderHook(
    ({ busy, enabled, limitMs = quietLimitMs }: CallProps) =>
      useVoiceConversation({
        busy,
        consumePendingResponse: vi.fn(),
        enabled,
        // As the composer passes it: a new callback each render.
        onQuietEnd: limitMs === null ? undefined : () => onQuietEnd(),
        onSubmit: async () => {
          response = { id: 'reply-1', pending: false, text: 'Hello back' }
        },
        onTranscribeAudio: async () => {
          if (mocks.state.transcribeFails) {
            throw new Error('timed out')
          }

          return mocks.state.transcript
        },
        pendingResponse: () => response,
        quietLimitMs: limitMs
      }),
    { initialProps: { busy: false, enabled: false } as CallProps }
  )

  return { hook, onQuietEnd }
}

/** Listening takes opened so far. */
const takes = () => mocks.handle.start.mock.calls.length

/** How long the newest take waits for speech before it closes with nothing said. */
const idleMs = () => mocks.handle.start.mock.calls.at(-1)?.[0].idleSilenceMs

const listening = (count: number) => waitFor(() => expect(takes()).toBe(count))

/** The open take runs for `ms` and closes: with nothing heard, or with `said` (the words the
 *  transcription returns; '' for a noise that was no words). */
async function closeTake(ms: number, said?: string) {
  mocks.state.heardSpeech = said !== undefined
  mocks.state.transcript = said ?? ''
  mocks.state.now += ms

  await act(async () => {
    mocks.state.onSilence?.()
  })
}

describe('useVoiceConversation quiet limit', () => {
  beforeEach(() => {
    vi.spyOn(Date, 'now').mockImplementation(() => mocks.state.now)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    vi.clearAllMocks()
    mocks.state.heardSpeech = false
    mocks.state.transcribeFails = false
    mocks.state.transcript = ''
    mocks.state.onSilence = null
    $voicePlayback.set({ audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' })
  })

  it('ends the call once nobody has spoken for the limit, at the limit', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    expect(idleMs()).toBe(12_000)

    await closeTake(12_000)
    await listening(2)
    await closeTake(12_000)
    await listening(3)
    // The third take is cut so that it ends when the limit does.
    expect(idleMs()).toBe(6_000)
    expect(onQuietEnd).not.toHaveBeenCalled()

    await closeTake(6_000)

    expect(onQuietEnd).toHaveBeenCalledTimes(1)
    expect(hook.result.current.status).toBe('idle')
    expect(takes()).toBe(3)
  })

  it('never ends a call without a limit on silence', async () => {
    const { hook, onQuietEnd } = renderCall(null)

    hook.rerender({ busy: false, enabled: true })

    for (let take = 1; take <= 6; take += 1) {
      await listening(take)
      expect(idleMs()).toBe(12_000)
      await closeTake(12_000)
    }

    await listening(7)
    expect(onQuietEnd).not.toHaveBeenCalled()
  })

  it('starts the count over after the user spoke, and does not count Hermes answering', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(12_000)
    await listening(2)
    await closeTake(12_000)
    await listening(3)

    // 29 s in, the user asks something; the answer takes a minute to say.
    await closeTake(5_000, 'Hello')
    await waitFor(() => expect(mocks.startSpeechStream).toHaveBeenCalled())
    mocks.state.now += 60_000
    await act(async () => {
      mocks.state.resolveSpeech?.('done')
    })

    await listening(4)
    expect(idleMs()).toBe(12_000)
    expect(onQuietEnd).not.toHaveBeenCalled()

    await closeTake(12_000)
    await listening(5)
    await closeTake(12_000)
    await listening(6)
    expect(onQuietEnd).not.toHaveBeenCalled()
    await closeTake(6_000)

    expect(onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('does not start the count over for a noise that was no words', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(12_000, '')
    await listening(2)
    await closeTake(12_000)
    await listening(3)
    expect(idleMs()).toBe(6_000)

    await closeTake(6_000, '')

    expect(onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('does not end the call while Hermes works on a typed turn, and counts again when the work is done', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    hook.rerender({ busy: true, enabled: true })

    await closeTake(40_000)
    expect(onQuietEnd).not.toHaveBeenCalled()

    // The take ended in the work: the call listens again after it, or it would never end.
    mocks.state.now += 60_000
    hook.rerender({ busy: false, enabled: true })
    await listening(2)
    expect(idleMs()).toBe(12_000)
    await closeTake(12_000)
    await listening(3)
    await closeTake(12_000)
    await listening(4)
    expect(onQuietEnd).not.toHaveBeenCalled()
    await closeTake(6_000)

    expect(onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('starts the count over when the user was heard but the transcription failed', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(12_000)
    await listening(2)
    await closeTake(12_000)
    await listening(3)
    mocks.state.transcribeFails = true
    await closeTake(10_000, 'Hello')

    await listening(4)
    expect(idleMs()).toBe(12_000)
    await closeTake(12_000)
    await listening(5)
    await closeTake(12_000)
    await listening(6)
    expect(onQuietEnd).not.toHaveBeenCalled()
    await closeTake(6_000)

    expect(onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('keeps the count when a take nobody was heard in fails to transcribe', async () => {
    const { hook } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(12_000)
    await listening(2)
    mocks.state.transcribeFails = true
    mocks.state.now += 6_000
    // "Send now" pressed in silence.
    await act(async () => hook.result.current.stopTurn())

    await listening(3)
    expect(idleMs()).toBe(12_000)
    await closeTake(6_000)
    await listening(4)
    expect(idleMs()).toBe(6_000)
  })

  it('listens again after a failed transcription that ended in a typed turn', async () => {
    const { hook } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    hook.rerender({ busy: true, enabled: true })
    mocks.state.transcribeFails = true
    await closeTake(5_000, 'Hello')
    expect(takes()).toBe(1)

    hook.rerender({ busy: false, enabled: true })
    await listening(2)
  })

  it.each([
    ['its recording is missing', null],
    ['its transcription fails', new Blob(['voice'], { type: 'audio/webm' })]
  ])('starts the count over after a spoken interruption when %s', async (_why, audio) => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(5_000, 'Hello')
    hook.rerender({ busy: true, enabled: true })
    await waitFor(() => expect(mocks.startSpeechStream).toHaveBeenCalled())

    // The user talks over the answer; it is cut, and Hermes' turn ends while they still talk.
    const barge = mocks.bargeMonitor.mock.calls.at(-1)?.[0] as BargeCallbacks
    act(() => barge.onSpeech(true))
    await act(async () => mocks.state.resolveSpeech?.('done'))
    expect(hook.result.current.status).toBe('listening')
    hook.rerender({ busy: false, enabled: true })
    mocks.state.now += 25_000
    mocks.state.transcribeFails = true
    await act(async () => barge.onUtterance(audio))

    await listening(2)
    expect(idleMs()).toBe(12_000)
    await closeTake(12_000)
    await listening(3)
    expect(idleMs()).toBe(12_000)
    expect(onQuietEnd).not.toHaveBeenCalled()
  })

  it('listens once the work is done when the call began while Hermes worked, and ends from there', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: true, enabled: true })
    await act(async () => {
      await Promise.resolve()
    })
    expect(takes()).toBe(0)

    mocks.state.now += 100_000
    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    expect(idleMs()).toBe(12_000)
    await closeTake(12_000)
    await listening(2)
    await closeTake(12_000)
    await listening(3)
    expect(onQuietEnd).not.toHaveBeenCalled()
    await closeTake(6_000)

    expect(onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('starts the count over after work that began and ended inside one listening take', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(12_000)
    await listening(2)
    await closeTake(12_000)
    await listening(3)
    expect(idleMs()).toBe(6_000)

    // Hermes works from second 25 to second 29 (a typed turn); the take closes at 30.
    mocks.state.now += 1_000
    hook.rerender({ busy: true, enabled: true })
    mocks.state.now += 4_000
    hook.rerender({ busy: false, enabled: true })
    await closeTake(1_000)

    expect(onQuietEnd).not.toHaveBeenCalled()
    await listening(4)
    expect(idleMs()).toBe(12_000)
    await closeTake(12_000)
    await listening(5)
    await closeTake(12_000)
    await listening(6)
    // 30 seconds after the work ended, not after the call began.
    expect(idleMs()).toBe(5_000)
    await closeTake(5_000)

    expect(onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('keeps any call listening after a turn it overlapped', async () => {
    // A take that ends in a typed turn.
    const during = renderCall(null)

    during.hook.rerender({ busy: false, enabled: true })
    await listening(1)
    during.hook.rerender({ busy: true, enabled: true })
    await closeTake(12_000)
    expect(takes()).toBe(1)
    during.hook.rerender({ busy: false, enabled: true })
    await listening(2)

    cleanup()
    mocks.handle.start.mockClear()

    // A call that begins in a running turn.
    const began = renderCall(null)

    began.hook.rerender({ busy: true, enabled: true })
    await act(async () => {
      await Promise.resolve()
    })
    expect(takes()).toBe(0)
    began.hook.rerender({ busy: false, enabled: true })
    await listening(1)
  })

  it('does not end the call while Hermes is talking', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(12_000)
    await listening(2)
    await closeTake(12_000)
    await listening(3)

    // A card is being asked aloud when the limit would be reached.
    $voicePlayback.set({ ...$voicePlayback.get(), status: 'speaking' })
    await closeTake(6_000)
    expect(onQuietEnd).not.toHaveBeenCalled()

    $voicePlayback.set({ ...$voicePlayback.get(), status: 'idle' })
    await listening(4)
    expect(idleMs()).toBe(12_000)
  })

  it('uses the limit of the call that starts, not the one the composer was mounted with', async () => {
    // Mounted with no call and no limit; then the wake phrase starts one.
    const wake = renderCall(null)

    wake.hook.rerender({ busy: false, enabled: true, limitMs: QUIET_LIMIT_MS })
    await listening(1)
    await closeTake(12_000)
    await listening(2)
    await closeTake(12_000)
    await listening(3)
    expect(idleMs()).toBe(6_000)
    await closeTake(6_000)

    expect(wake.onQuietEnd).toHaveBeenCalledTimes(1)

    // The next call is started by hand: no limit.
    wake.hook.rerender({ busy: false, enabled: false, limitMs: null })
    wake.hook.rerender({ busy: false, enabled: true, limitMs: null })

    for (let take = 4; take <= 8; take += 1) {
      await listening(take)
      expect(idleMs()).toBe(12_000)
      await closeTake(12_000)
    }

    expect(wake.onQuietEnd).toHaveBeenCalledTimes(1)
  })

  it('starts a new count with each call', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(12_000)
    await listening(2)

    hook.rerender({ busy: false, enabled: false })
    mocks.state.now += 60_000
    hook.rerender({ busy: false, enabled: true })

    await listening(3)
    expect(idleMs()).toBe(12_000)
    expect(onQuietEnd).not.toHaveBeenCalled()
  })

  it('does not count the time the call was muted', async () => {
    const { hook, onQuietEnd } = renderCall(QUIET_LIMIT_MS)

    hook.rerender({ busy: false, enabled: true })
    await listening(1)
    await closeTake(12_000)
    await listening(2)

    act(() => hook.result.current.toggleMute())
    mocks.state.now += 120_000
    act(() => hook.result.current.toggleMute())

    await listening(3)
    expect(idleMs()).toBe(12_000)
    expect(onQuietEnd).not.toHaveBeenCalled()
  })
})
