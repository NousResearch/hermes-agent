// A finished answer the user talked over is never lost, and never read after a correction
// abandoned it. Rig e-bike run: the long answer landed while "How far along are you?" was still
// being said, and only the next turn's one-line reply was heard. Rig chained steer take: the Paris
// answer landed while "Actually, swap Paris for Rome." was still being said, and was read first.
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
  /** The playing clip's cut, if one plays. */
  cut: null as null | (() => void),
  /** Lines that played to their end, uncut. */
  heard: [] as string[],
  /** Lines that began playing. */
  started: [] as string[]
}))

/** One speaker, like the real playback layer: a new line (or Stop) cuts the one playing. A reply
 *  plays for a while; the short acknowledgement lines are quick. */
function playOnSpeaker(text: string): Promise<boolean> {
  mocks.cut?.()
  mocks.started.push(text)

  return new Promise(resolve => {
    const timer = setTimeout(
      () => {
        mocks.cut = null
        mocks.heard.push(text)
        resolve(true)
      },
      text.length > 20 ? 1_500 : 50
    )

    mocks.cut = () => {
      clearTimeout(timer)
      mocks.cut = null
      resolve(false)
    }
  })
}

vi.mock('@/lib/voice-barge-in', () => ({
  monitorSpeechDuringPlayback: (handlers: BargeHandlers) => {
    mocks.barge.push(handlers)

    return vi.fn()
  }
}))
vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: (text: string) => playOnSpeaker(text),
  startSpeechStream: vi.fn(async () => null),
  stopVoicePlayback: () => mocks.cut?.(),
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

const ANSWER = 'My pick is the Aventon Level 4 REC.'
const STATUS_REPLY = 'The research is complete: I picked the Aventon Level 4 REC.'
const ROME_REPLY = 'Rome replaces Paris. Lisbon is still the warmest at 15 degrees.'

/** The thread as the composer sees it: replies in order, the spoken anchor on the last one consumed. */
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

/** A chained research turn running (busy) with the mid-turn speech monitor armed. */
async function researchTurn(onAside?: (text: string) => Promise<boolean>, activeToolLabel?: () => null | string) {
  const chat = thread()
  const heard = ['Research the five best reviewed commuter e-bikes and tell me which one you would pick.']
  const submitted: string[] = []
  let setBusy: (busy: boolean) => void = () => undefined

  const followUps: boolean[] = []

  const onSubmit = vi.fn(async (text: string, followsUnheardAnswer?: boolean) => {
    submitted.push(text)
    followUps.push(Boolean(followsUnheardAnswer))
    setBusy(true)
  })

  const hook = renderHook(
    ({ busy }) =>
      useVoiceConversation({
        activeToolLabel,
        busy,
        consumePendingResponse: chat.consume,
        enabled: true,
        onAside,
        onInterrupt: vi.fn(),
        onSubmit,
        onTranscribeAudio: async () => heard.shift() ?? '',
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
  await waitFor(() => expect(mocks.barge).toHaveLength(1))

  return { chat, followUps, heard, hook, setBusy, submitted }
}

beforeEach(() => {
  $autoSpeakReplies.set(true)
  vi.clearAllMocks()
  mocks.barge.length = 0
  mocks.cut = null
  mocks.heard.length = 0
  mocks.started.length = 0
})

afterEach(() => {
  $autoSpeakReplies.set(false)
  cleanup()
})

describe('chained Voice Chat: the answer that finishes while the user talks', () => {
  it('the words go out at once as its follow-up, and the answer is not read before that reply', async () => {
    const { chat, followUps, heard, setBusy, submitted } = await researchTurn()

    heard.push('Actually, swap Paris for Rome.')
    // The user starts talking while the task runs ...
    await act(async () => {
      mocks.barge[0].onSpeech(false)
    })
    // ... and the turn finishes before their words are transcribed.
    await act(async () => {
      chat.replies.push({ id: 'assistant-stream-1', pending: false, text: ANSWER })
      setBusy(false)
    })
    await act(async () => {
      mocks.barge[0].onUtterance(new Blob(['a']))
    })

    await waitFor(() => expect(submitted).toHaveLength(2), { timeout: 4_000 })
    // The turn they start is told its answer was never heard, and says it again as changed.
    expect(submitted[1]).toBe('Actually, swap Paris for Rome.')
    expect(followUps).toEqual([false, true])
    await act(async () => {
      chat.replies.push({ id: 'assistant-stream-2', pending: false, text: ROME_REPLY })
      setBusy(false)
    })
    await waitFor(() => expect(mocks.heard).toContain(ROME_REPLY), { timeout: 4_000 })
    expect(mocks.heard).not.toContain(ANSWER)
  })

  it('waits for the user to stop talking before it starts playing', async () => {
    // Rig steer run: the answer started playing under "Actually, swap Paris for Rome."; echo
    // cancellation muted the rest, the capture heard a pause and only "Actually, swap" went out.
    const { chat, heard, setBusy } = await researchTurn()

    heard.push('Actually, swap Paris for Rome.')
    await act(async () => {
      mocks.barge[0].onSpeech(false)
    })
    await act(async () => {
      chat.replies.push({ id: 'assistant-stream-1', pending: false, text: ANSWER })
      setBusy(false)
    })
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 300))
    })
    expect(mocks.started).not.toContain(ANSWER)

    await act(async () => {
      mocks.barge[0].onUtterance(new Blob(['a']))
    })
    await waitFor(() => expect(mocks.started).toContain(ANSWER), { timeout: 4_000 })
  })

  it('a status question the finishing turn ran as a follow-up turn hears the answer once, from that reply', async () => {
    const onAside = vi.fn(async () => true)
    const { chat, heard, setBusy, submitted } = await researchTurn(onAside)

    heard.push('How far along are you?')
    await act(async () => {
      mocks.barge[0].onSpeech(false)
      mocks.barge[0].onUtterance(new Blob(['a']))
    })
    await waitFor(() => expect(onAside).toHaveBeenCalledWith('How far along are you?'))

    // No tool ran when the aside landed: the turn writes its answer and ends without taking it.
    await act(async () => {
      chat.replies.push({ id: 'assistant-stream-1', pending: false, text: ANSWER })
      setBusy(false)
    })
    // The gateway runs the note as a follow-up turn, told the answer was never heard.
    await act(async () => {
      setBusy(true)
    })
    await act(async () => {
      chat.replies.push({ id: 'assistant-stream-2', pending: false, text: STATUS_REPLY })
      setBusy(false)
    })

    await waitFor(() => expect(mocks.heard).toContain(STATUS_REPLY), { timeout: 4_000 })
    expect(mocks.heard).not.toContain(ANSWER)
    expect(submitted).toHaveLength(1)
  })

  it('an aside taken while a tool runs joins the turn: the reply written after it is spoken at once', async () => {
    const onAside = vi.fn(async () => true)
    const { chat, heard, setBusy } = await researchTurn(onAside, () => 'web_search')

    heard.push('How far along are you?')
    await act(async () => {
      mocks.barge[0].onSpeech(false)
      mocks.barge[0].onUtterance(new Blob(['a']))
    })
    await waitFor(() => expect(onAside).toHaveBeenCalledWith('How far along are you?'))
    await act(async () => {
      chat.replies.push({ id: 'assistant-stream-1', pending: false, text: STATUS_REPLY })
      setBusy(false)
    })

    await waitFor(() => expect(mocks.heard).toContain(STATUS_REPLY), { timeout: 2_000 })
  })

  it.each([
    ['its follow-up turn shows: only that reply is spoken', true],
    ['no follow-up turn shows: the answer is spoken after all', false]
  ])(
    'an aside reaching the turn after its answer was written: %s',
    async (_, followUp) => {
      const onAside = vi.fn(async () => true)
      const { chat, heard, setBusy, submitted } = await researchTurn(onAside)

      heard.push('Actually, swap Paris for Rome.')
      await act(async () => {
        mocks.barge[0].onSpeech(false)
      })
      // The answer is written while the user is still talking; the turn has not ended yet.
      await act(async () => {
        chat.replies.push({ id: 'assistant-stream-1', pending: false, text: ANSWER })
      })
      await act(async () => {
        mocks.barge[0].onUtterance(new Blob(['a']))
      })
      await waitFor(() => expect(onAside).toHaveBeenCalledWith('Actually, swap Paris for Rome.'))
      await act(async () => {
        setBusy(false)
      })

      // The follow-up's row reaches the chat a beat after the turn ended.
      await act(async () => {
        await new Promise(resolve => setTimeout(resolve, 1_500))
      })

      if (followUp) {
        // The gateway runs the aside as a follow-up turn, which answers again.
        await act(async () => {
          setBusy(true)
          chat.replies.push({ id: 'assistant-stream-2', pending: false, text: ROME_REPLY })
        })
        await act(async () => {
          setBusy(false)
        })
        await waitFor(() => expect(mocks.heard).toContain(ROME_REPLY), { timeout: 4_000 })
        expect(mocks.heard).not.toContain(ANSWER)
      } else {
        await waitFor(() => expect(mocks.heard).toContain(ANSWER), { timeout: 8_000 })
      }

      expect(submitted).toHaveLength(1)
    },
    15_000
  )
})
