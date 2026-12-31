// Speaking to chained Voice Chat while a turn runs: a side question or "how's it going?" joins that
// turn (it answers briefly and keeps working), a cancel phrase still interrupts it.
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { endAudibleSpeech } from '@/lib/voice-audible-speech'
import { $autoSpeakReplies } from '@/store/voice-prefs'
import type { VoicePrompts } from '@/store/voice-prompts'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

interface BargeHandlers {
  onSpeech: (duringPlayback: boolean) => void
  onUtterance: (audio: Blob | null) => void
}

const mocks = vi.hoisted(() => ({
  barge: [] as BargeHandlers[],
  playSpeechText: vi.fn(async (_text: string, _options: { onFirstAudio?: () => void }) => true)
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

/** Longer than the loop waits for a stopped turn to settle. */
const INTERRUPT_SETTLES_MS = 5_500

/** A chained turn running Hermes' research ("busy"), with its mid-turn speech monitor armed (and, given
 *  `voicePrompts`, their card read aloud). */
async function runningTurn(
  said: string,
  voicePrompts?: VoicePrompts,
  onStopWord?: () => void,
  transcribed = async () => {}
) {
  const heard = ['Find the top three stories on Hacker News.', said]
  const parkText = vi.fn()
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
        onStopWord,
        onSubmit,
        onTranscribeAudio: async () => {
          if (heard.length === 1) {
            await transcribed()
          }

          return heard.shift() ?? ''
        },
        parkText,
        pendingResponse: () => null,
        voicePrompts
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

  const card = voicePrompts?.pending()

  if (card) {
    await waitFor(() => expect(mocks.playSpeechText.mock.calls.map(([text]) => text)).toContain(card.question))
  }
  const acks = mocks.playSpeechText.mock.calls.length

  // The user talks while Hermes works.
  await act(async () => {
    mocks.barge[0].onSpeech(false)
    mocks.barge[0].onUtterance(new Blob(['a']))
  })

  return { acks, hook, onAside, onInterrupt, onSubmit, parkText }
}

beforeEach(() => {
  $autoSpeakReplies.set(true)
  vi.clearAllMocks()
  mocks.playSpeechText.mockImplementation(async () => true)
  endAudibleSpeech()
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

  it.each(['Cancel that.', 'Abbrechen!', '取消。'])(
    '"%s" stops the running turn and is no request of its own',
    async said => {
      const { hook, onAside, onInterrupt, onSubmit, parkText } = await runningTurn(said)

      await waitFor(() => expect(onInterrupt).toHaveBeenCalledOnce())
      hook.rerender({ busy: false })
      await waitFor(() => expect(hook.result.current.status).toBe('listening'))
      expect(onInterrupt).toHaveBeenCalledOnce()
      expect(onAside).not.toHaveBeenCalled()
      expect(onSubmit).toHaveBeenCalledOnce()
      expect(parkText).not.toHaveBeenCalled()
    }
  )

  it.each(['Cancel that.', 'Abbrechen!'])(
    '"%s" is not left in the message box when the turn is slow to stop',
    async said => {
      const { hook, onInterrupt, onSubmit, parkText } = await runningTurn(said)

      await waitFor(() => expect(onInterrupt).toHaveBeenCalledOnce())
      await act(async () => {
        await new Promise(resolve => setTimeout(resolve, INTERRUPT_SETTLES_MS))
      })
      expect(parkText).not.toHaveBeenCalled()
      hook.rerender({ busy: false })
      await waitFor(() => expect(hook.result.current.status).toBe('listening'))
      expect(onSubmit).toHaveBeenCalledOnce()
    },
    15_000
  )

  it.each(['Cancel that.', 'Abbrechen!'])(
    '"%s" transcribed after the turn ended: the call just listens again',
    async said => {
      let transcribed: () => void = () => undefined
      const slow = () => new Promise<void>(resolve => (transcribed = resolve))
      const { hook, onInterrupt, onSubmit } = await runningTurn(said, undefined, undefined, slow)

      hook.rerender({ busy: false })
      await act(async () => transcribed())
      await waitFor(() => expect(hook.result.current.status).toBe('listening'))
      expect(onInterrupt).not.toHaveBeenCalled()
      expect(onSubmit).toHaveBeenCalledOnce()
    }
  )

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

  it('an unclear answer to a card keeps the turn and has the card read again (#176125)', async () => {
    const prompt = {
      choices: ['Cancel', 'Send'],
      key: 'clarify:r1:q0',
      kind: 'clarify' as const,
      question: 'Send the invoice to Dana?',
      sessionId: 's1'
    }

    const answer = vi.fn(async () => 'again' as const)
    const { onAside, onInterrupt, onSubmit } = await runningTurn("Don't send it.", {
      answer,
      pending: () => prompt,
      speech: (p, again) => (again ? `Again: ${p.question}` : p.question)
    })

    await waitFor(() => expect(answer).toHaveBeenCalledExactlyOnceWith(prompt, "Don't send it."))
    await waitFor(() =>
      expect(mocks.playSpeechText.mock.calls.map(([text]) => text)).toContain('Again: Send the invoice to Dana?')
    )
    expect(onAside).not.toHaveBeenCalled()
    expect(onInterrupt).not.toHaveBeenCalled()
    expect(onSubmit).toHaveBeenCalledOnce()
  })

  it('"Cancel" answers a card that offers it instead of ending the chat', async () => {
    const prompt = {
      choices: ['Cancel', 'Send'],
      key: 'clarify:r1:q0',
      kind: 'clarify' as const,
      question: 'Send the invoice to Dana?',
      sessionId: 's1'
    }

    const answer = vi.fn(async () => true)
    const { hook, onInterrupt } = await runningTurn('Cancel.', {
      answer,
      pending: () => prompt,
      speech: p => p.question
    })

    await waitFor(() => expect(answer).toHaveBeenCalledExactlyOnceWith(prompt, 'Cancel.'))
    expect(onInterrupt).not.toHaveBeenCalled()
    expect(hook.result.current.status).toBe('thinking')
  })

  const cancelOrSend = {
    choices: ['Cancel', 'Send'],
    key: 'clarify:r1:q0',
    kind: 'clarify' as const,
    question: 'Send the invoice to Dana?',
    sessionId: 's1'
  }

  it.each([[[]], [['Paris', 'Rome']], [['Cancel', 'Send']]])(
    '"Goodbye." to a card with options %j ends the chat',
    async choices => {
      const answer = vi.fn(async () => true)
      const onStopWord = vi.fn()
      const prompt = { ...cancelOrSend, choices }
      const voicePrompts = { answer, pending: () => prompt, speech: (p: { question: string }) => p.question }
      const { hook, onInterrupt } = await runningTurn('Goodbye.', voicePrompts, onStopWord)

      // It stops the task, then listens once more ("Stop. Actually, ..."): nothing follows.
      await waitFor(() => expect(onInterrupt).toHaveBeenCalledOnce())
      hook.rerender({ busy: false })
      await waitFor(() => expect(hook.result.current.status).toBe('listening'))
      await act(async () => {
        hook.result.current.stopTurn()
      })

      await waitFor(() => expect(onStopWord).toHaveBeenCalledOnce())
      expect(answer).not.toHaveBeenCalled()
    }
  )

  it.each(['Send the invoice to Dana?', '2, Send.'])(
    'a card read over a relayed voice that hears itself (%j) is not read again',
    async echo => {
      // The relay plays without saying which text its audio is; it is cut when the microphone hears it.
      mocks.playSpeechText.mockImplementation((text, options) => {
        if (text !== cancelOrSend.question) {
          return Promise.resolve(true)
        }

        options.onFirstAudio?.()

        return new Promise(() => undefined)
      })
      const answer = vi.fn(async () => 'again' as const)

      const { onAside, onInterrupt } = await runningTurn(echo, {
        answer,
        pending: () => cancelOrSend,
        speech: p => p.question
      })

      await act(async () => {
        await new Promise(resolve => setTimeout(resolve, 1_000))
      })

      expect(answer).not.toHaveBeenCalled()
      expect(mocks.playSpeechText.mock.calls.filter(([text]) => text === cancelOrSend.question)).toHaveLength(1)
      expect(onAside).not.toHaveBeenCalled()
      expect(onInterrupt).not.toHaveBeenCalled()
    }
  )

  it.each(['Send.', 'Cancel please.'])('%j while the card is read aloud is an answer', async said => {
    const speech = 'Send the invoice to Dana? Your options: 1, Cancel; 2, Send.'
    mocks.playSpeechText.mockImplementation(async (_text, options) => {
      options.onFirstAudio?.()

      return true
    })
    const answer = vi.fn(async () => true)
    const card = { ...cancelOrSend, question: speech }
    await runningTurn(said, { answer, pending: () => card, speech: p => p.question })

    await waitFor(() => expect(answer).toHaveBeenCalledExactlyOnceWith(card, said))
  })

  it('a card that comes up while the answer to the one before is on its way is read once', async () => {
    let pending = cancelOrSend
    let settle: (answered: boolean) => void = () => undefined
    const answer = vi.fn(() => new Promise<boolean>(resolve => (settle = resolve)))
    const readings = () => mocks.playSpeechText.mock.calls.filter(([text]) => text === 'Which city?').length

    await runningTurn('Send.', { answer, pending: () => pending, speech: p => p.question })
    await waitFor(() => expect(answer).toHaveBeenCalledOnce())
    pending = { ...cancelOrSend, key: 'clarify:r2:q0', question: 'Which city?' }
    await waitFor(() => expect(readings()).toBe(1))
    await act(async () => {
      settle(true)
      await new Promise(resolve => setTimeout(resolve, 1_000))
    })

    expect(readings()).toBe(1)
  })
})
