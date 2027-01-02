// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { clearLiveGrants } from '@/lib/voice-live-grant'
import { $clarifyRequests, $settledClarifyResults, setClarifyRequest } from '@/store/clarify'
import { $gateway } from '@/store/gateway'
import { clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { $voiceStopPhraseConfig } from '@/store/voice-prefs'
import { answerVoicePrompt, pendingVoicePrompt, voicePromptSpeech } from '@/store/voice-prompts'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

// A question card answered by voice in a live call: the real hook, card store and Grok Voice
// transport. Only the socket and the gateway are stand-ins; the events are xAI's documented ones.

class FakeSocket {
  static last: FakeSocket | null = null
  onclose: ((event: { code: number }) => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onopen: (() => void) | null = null
  readyState = 0
  sent: string[] = []

  constructor() {
    FakeSocket.last = this
  }

  close() {}

  send(data: string) {
    this.sent.push(data)
  }
}

const socket = () => FakeSocket.last as FakeSocket
const tick = (ms: number) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)))
const answers = vi.fn(async (_method: string, _params?: unknown) => ({}))

const copy = {
  approval: (what: string) => `Hermes wants to ${what}. Say yes or no.`,
  choices: (list: string) => `Your options: ${list}.`,
  notChosen: 'I have not chosen anything.'
}

/** Past an utterance's settle, inside the wait for more words after a stop phrase. */
const STOP_SETTLED_MS = 1_800
const QUESTION = 'Send the invoice to Dana?'
/** The user's words the card was answered with; empty while it is open. */
const answered = () => answers.mock.calls.map(call => JSON.stringify(call)).join('\n')
const cardOpen = () => pendingVoicePrompt('s1') !== null
/** How often the voice was told to read the card. */
const readings = (question = QUESTION) =>
  socket().sent.filter(data => data.includes(JSON.stringify(question).slice(1, -1))).length

const askCard = (choices: null | string[], question = QUESTION) =>
  setClarifyRequest({
    questions: [{ choices, multiSelect: false, qid: 'q0', question }],
    requestId: 'r1',
    sessionId: 's1'
  })

/** A call whose task is running, with its card (if any) read aloud. */
async function runningTask(raiseCard?: () => void) {
  const onStopWord = vi.fn()
  const onInterrupt = vi.fn()
  const onSubmit = vi.fn()

  const hook = renderHook(
    (props: { busy: boolean }) =>
      useVoiceLiveConversation({
        busy: props.busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode: 'grok-live',
        onInterrupt,
        onStopWord,
        onSubmit,
        pendingResponse: () => null,
        seedHistory: () => [],
        voicePrompts: {
          answer: answerVoicePrompt,
          pending: () => pendingVoicePrompt('s1'),
          speech: (prompt, again) => voicePromptSpeech(prompt, copy, again)
        }
      }),
    { initialProps: { busy: false } }
  )

  await act(async () => {
    const starting = hook.result.current.start()
    await vi.waitFor(() => expect(FakeSocket.last?.onopen).toBeTruthy(), { interval: 1 })
    socket().readyState = 1
    socket().onopen?.()
    await starting
  })
  vi.useFakeTimers()

  const receive = async (...events: Array<Record<string, unknown>>) => {
    act(() => events.forEach(event => socket().onmessage?.({ data: JSON.stringify(event) })))
    await tick(50)
  }

  let items = 0

  const speech = () =>
    receive({ type: 'input_audio_buffer.speech_started' }, { type: 'input_audio_buffer.speech_stopped' })

  const words = (transcript: string) =>
    receive({ item_id: `m${++items}`, transcript, type: 'conversation.item.input_audio_transcription.completed' })

  const say = async (transcript: string) => {
    await speech()
    await words(transcript)
  }

  const call = (name: string, args: object = {}) => {
    const id = `r${++items}`

    return receive(
      { response: { id }, type: 'response.created' },
      {
        arguments: JSON.stringify(args),
        call_id: `c${id}`,
        name,
        response_id: id,
        type: 'response.function_call_arguments.done'
      },
      { response: { id, status: 'completed' }, type: 'response.done' }
    )
  }

  await receive({ type: 'session.updated' })
  await say('Prepare the March invoice for Dana.')
  await call('ask_hermes', { request: 'Prepare the March invoice' })
  hook.rerender({ busy: true })
  expect(onSubmit).toHaveBeenCalledOnce()

  if (raiseCard) {
    raiseCard()
    await tick(5_000)
  }

  return { call, onInterrupt, onStopWord, onSubmit, say, speech, words }
}

beforeEach(() => {
  clearLiveGrants()
  answers.mockClear()
  FakeSocket.last = null
  $gateway.set({ request: answers } as unknown as ReturnType<typeof $gateway.get>)
  vi.stubGlobal('WebSocket', FakeSocket)
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      api: vi.fn(async () => ({
        ok: true,
        session_update: { session: {}, type: 'session.update' },
        token: 't',
        url: 'wss://x'
      }))
    }
  })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [], getTracks: () => [] }) }
  })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  $gateway.set(null)
  $clarifyRequests.set({})
  $settledClarifyResults.set({})
  clearAllPrompts()
  $voiceStopPhraseConfig.set({ mode: 'default' })
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('Cancel / Send', () => {
  it.each(["Don't send it.", 'Please skip the second option.'])(
    '%j picks nothing: the card is read once more',
    async said => {
      const { onStopWord, say } = await runningTask(() => askCard(['Cancel', 'Send']))
      expect(readings()).toBe(1)
      await say(said)
      await tick(30_000)

      expect(answered()).toBe('')
      expect(cardOpen()).toBe(true)
      expect(readings()).toBe(2)
      expect(onStopWord).not.toHaveBeenCalled()
    }
  )

  it.each([
    ['The second one, please.', 'Send'],
    ['Send.', 'Send'],
    ['Cancel.', 'Cancel']
  ])('%j answers at once, and the call goes on', async (said, choice) => {
    const { onInterrupt, onStopWord, say } = await runningTask(() => askCard(['Cancel', 'Send']))
    await say(said)
    await tick(10_000)

    expect(answered()).toContain(`"${choice}"`)
    expect(readings()).toBe(1)
    expect(onStopWord).not.toHaveBeenCalled()
    expect(onInterrupt).not.toHaveBeenCalled()
  })

  it.each(['at once', 'after the card was answered', 'before its words are written'])(
    '"Cancel" stays the answer when the voice also calls cancel_hermes %s',
    async when => {
      const { call, onInterrupt, onStopWord, speech, words } = await runningTask(() => askCard(['Cancel', 'Send']))
      await speech()

      if (when === 'before its words are written') {
        await call('cancel_hermes')
      }

      await words('Cancel.')

      if (when === 'after the card was answered') {
        await tick(3_000)
      }

      if (when !== 'before its words are written') {
        await call('cancel_hermes')
      }

      await tick(10_000)

      expect(answered()).toContain('"Cancel"')
      expect(answers).toHaveBeenCalledOnce()
      expect(onInterrupt).not.toHaveBeenCalled()
      expect(onStopWord).not.toHaveBeenCalled()
    }
  )

  it('a refusal the voice takes for a cancel keeps the task and the card', async () => {
    const { call, onInterrupt, say } = await runningTask(() => askCard(['Cancel', 'Send']))
    await say("Don't send it.")
    await call('cancel_hermes')
    await tick(10_000)

    expect(onInterrupt).not.toHaveBeenCalled()
    expect(cardOpen()).toBe(true)
  })
})

describe('A stop phrase that names no option ends the call', () => {
  // The card in each language, its cancel word, and a goodbye set as a stop phrase of the user's own.
  const LANGUAGES: Array<[string, string, string, string]> = [
    ['English', 'Cancel', 'Send', 'See you later'],
    ['German', 'Abbrechen', 'Senden', 'Tschüss'],
    ['French', 'Annuler', 'Envoyer', 'Au revoir'],
    ['Spanish', 'Cancelar', 'Enviar', 'Adiós'],
    ['Italian', 'Annulla', 'Invia', 'Arrivederci'],
    ['Japanese', 'キャンセル', '送信', 'さようなら'],
    ['Chinese', '取消', '发送', '再见']
  ]

  const CASES = LANGUAGES.flatMap(([language, cancel, send, bye]) =>
    [null, ['Paris', 'Rome'], [cancel, send]].flatMap(choices =>
      ['Stop.', 'Goodbye.', `${bye}.`].map(
        said => [language, choices?.join(' / ') ?? 'no options', said, choices, bye] as const
      )
    )
  )

  it.each(CASES)('%s, %s: %j', async (_language, _card, said, choices, bye) => {
    $voiceStopPhraseConfig.set({ mode: 'custom', phrases: ['stop', 'goodbye', bye] })
    const { onStopWord, say } = await runningTask(() => askCard(choices && [...choices]))
    await say(said)
    await tick(10_000)

    expect(onStopWord).toHaveBeenCalledOnce()
    expect(answered()).toBe('')
    expect(readings()).toBe(1)
  })

  it.each(LANGUAGES)(
    '%s: %s of a card that offers it is its answer, also as a stop phrase',
    async (_language, cancel, send) => {
      $voiceStopPhraseConfig.set({ mode: 'custom', phrases: ['stop', cancel] })
      const { onStopWord, say } = await runningTask(() => askCard([cancel, send]))
      await say(`${cancel}.`)
      await tick(10_000)

      expect(onStopWord).not.toHaveBeenCalled()
      expect(answered()).toContain(`"${cancel}"`)
    }
  )

  it('also when the voice hands "Stop." over as a request', async () => {
    const { call, onStopWord, onSubmit, say } = await runningTask(() => askCard(null, 'Which hotel?'))
    await say('Stop.')
    await call('ask_hermes', { request: 'Stop' })
    await tick(10_000)

    expect(onStopWord).toHaveBeenCalledOnce()
    expect(onSubmit).toHaveBeenCalledOnce()
  })

  it('"Stop. The second one." is an answer', async () => {
    const { onStopWord, say } = await runningTask(() => askCard(['Paris', 'Rome'], 'Which city?'))
    await say('Stop.')
    await tick(STOP_SETTLED_MS)
    await say('The second one.')
    await tick(10_000)

    expect(onStopWord).not.toHaveBeenCalled()
    expect(answered()).toContain('"Rome"')
  })

  it('an approval keeps its handling: "Stop." denies it and ends the call', async () => {
    const { onStopWord, say } = await runningTask(() =>
      setApprovalRequest({
        command: 'rm -rf build',
        description: 'delete the build folder',
        requestId: 'a1',
        sessionId: 's1'
      })
    )

    await say('Stop.')
    await tick(10_000)

    expect(answered()).toContain('"deny"')
    expect(onStopWord).toHaveBeenCalledOnce()
  })
})

describe("cancel_hermes that is not the card's", () => {
  it.each([
    ['without a card', undefined, 'Cancel that.'],
    ['on a card without that option', ['Paris', 'Rome'], 'Cancel that.']
  ])('%s it stops the task', async (_name, choices, said) => {
    const { call, onInterrupt, say } = await runningTask(choices && (() => askCard(choices)))
    await say(said)
    await call('cancel_hermes')
    await tick(3_000)

    expect(onInterrupt).toHaveBeenCalledOnce()
  })
})

describe('A card that hears itself', () => {
  const spoken = `${QUESTION} Your options: 1, Cancel; 2, Send.`

  it.each([spoken, QUESTION, 'the invoice to Dana your options', '1, Cancel; 2, Send.', '2, Send.'])(
    '%j is not an answer and the card is not read again',
    async echo => {
      const { onStopWord, onSubmit, say } = await runningTask(() => askCard(['Cancel', 'Send']))

      for (let i = 0; i < 3; i++) {
        await say(echo)
        await tick(1_500)
      }

      expect(readings()).toBe(1)
      expect(answered()).toBe('')
      expect(cardOpen()).toBe(true)
      expect(onSubmit).toHaveBeenCalledOnce()
      expect(onStopWord).not.toHaveBeenCalled()
    }
  )

  it('after an unclear answer it is read once, however often it then hears itself, and still takes an answer', async () => {
    const { say } = await runningTask(() => askCard(['Cancel', 'Send']))
    await say("Don't send it.")
    await tick(5_000)
    expect(readings()).toBe(2)

    for (let i = 0; i < 3; i++) {
      await say(`I have not chosen anything. ${spoken}`)
      await tick(2_000)
    }

    expect(readings()).toBe(2)
    await say('Cancel')
    await tick(2_000)
    expect(answered()).toContain('"Cancel"')
  })

  it("the same words long after the reading are the user's", async () => {
    const { say } = await runningTask(() => askCard(['Cancel', 'Send']))
    await tick(30_000)
    await say('Send the invoice to Dana.')
    await tick(5_000)

    expect(readings()).toBe(2)
    expect(cardOpen()).toBe(true)
  })
})
