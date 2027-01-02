import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, type Mock, vi } from 'vitest'

import { readCardAnswer, type VoicePrompt, type VoicePrompts } from '@/store/voice-prompts'
import type { fakeSharedMic as FakeSharedMic } from '@/test/fake-shared-mic'

import type { MicRecorderOptions, MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'
import { isDoubtAnswered } from './voice-conversation-heard'

// A short answer over a reply on speakers, through the real hook and the real barge monitor. The
// microphone, playback and speech-to-text are stand-ins driven by hand.

type Mic = ReturnType<typeof FakeSharedMic>

const room = vi.hoisted(() => ({ clock: 0, mics: [] as Mic[], opens: async () => undefined as void }))

const playback = vi.hoisted(() => ({
  finish: null as (() => void) | null,
  play: vi.fn(),
  stop: vi.fn()
}))

vi.mock('@/lib/voice-playback', async () => {
  const { markSpeechAudible } = await import('@/lib/voice-audible-speech')
  const { $voicePlayback } = await import('@/store/voice-playback')

  const settle = () => playback.finish?.()

  return {
    isVoiceReplyAudible: () => $voicePlayback.get().status === 'speaking',
    markVoicePlaybackInterrupted: vi.fn(),
    playSpeechText: (text: string, options: { prerendered?: unknown }) => {
      if (options.prerendered) {
        return Promise.resolve(true)
      }

      playback.play(text)
      const ended = markSpeechAudible(text)
      $voicePlayback.set({ ...$voicePlayback.get(), status: 'speaking' })

      return new Promise<boolean>(resolve => {
        playback.finish = () => {
          playback.finish = null
          ended()
          $voicePlayback.set({ ...$voicePlayback.get(), status: 'idle' })
          resolve(true)
        }
      })
    },
    silenceVoicePlayback: vi.fn(),
    startSpeechStream: async () => null,
    stopVoicePlayback: () => {
      playback.stop()
      settle()
    },
    takeVoicePlaybackInterrupted: vi.fn()
  }
})

vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

vi.mock('@/lib/voice-client-direct', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchVoiceClientConfigFor: async () => null
}))

const recorderLevel = atom(0)

const recorder = {
  cancel: vi.fn(),
  start: vi.fn(async (_options?: MicRecorderOptions) => undefined),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => null)
}

vi.mock('./use-mic-recorder', async () => {
  const { fakeSharedMic } = await import('@/test/fake-shared-mic')

  return {
    openSharedMic: async () => {
      await room.opens()
      const mic = fakeSharedMic({ audioTimeMs: () => room.clock })
      room.mics.push(mic)

      return mic.mic
    },
    useMicRecorder: () => ({ handle: recorder, levelStore: recorderLevel })
  }
})

class FakeRecorder {
  static isTypeSupported = () => true
  mimeType = 'audio/webm'
  ondataavailable: ((event: { data: Blob }) => void) | null = null
  onstop: (() => void) | null = null
  state = 'inactive'
  start() {
    this.state = 'recording'
  }
  stop() {
    this.state = 'inactive'
    this.ondataavailable?.({ data: new Blob(['words']) })
    this.onstop?.()
  }
}

const TRAIN = 'Should I book another train tomorrow?'

beforeEach(() => {
  vi.clearAllMocks()
  vi.stubGlobal('MediaRecorder', FakeRecorder)
  recorderLevel.set(0)
  room.clock = 0
  room.mics.length = 0
  room.opens = async () => undefined
  recorder.stop.mockResolvedValue(null)
})

afterEach(() => {
  cleanup()
  playback.finish?.()
  vi.unstubAllGlobals()
})

/** A call whose reply `text` is being read over speakers. `echoPath`: the uncancelled capture says so. */
async function hearing(text: string, voicePrompts?: VoicePrompts, echoPath = true) {
  const state = { reply: null as { id: string; pending: boolean; text: string } | null }
  const turn = { begins: () => undefined as void }
  // A sent message makes the agent busy, as in the app.
  const onSubmit = vi.fn(async (_text: string) => turn.begins())
  const onAside = vi.fn(async (_text: string) => true)
  const onStopWord = vi.fn()
  const answers: ((text: string) => void)[] = []

  const onTranscribeAudio = vi.fn(async () => new Promise<string>(resolve => void answers.push(resolve)))

  const hook = renderHook(
    ({ busy }: { busy: boolean }) =>
      useVoiceConversation({
        activeToolLabel: () => 'terminal',
        busy,
        consumePendingResponse: () => {
          state.reply = null
        },
        enabled: true,
        onAside,
        onSubmit,
        onTranscribeAudio,
        onStopWord,
        pendingResponse: () => state.reply,
        voicePrompts
      }),
    { initialProps: { busy: false } }
  )

  turn.begins = () => hook.rerender({ busy: true })

  const pause = (ms = 0) => act(async () => new Promise<void>(resolve => void setTimeout(resolve, ms)))

  const transcribed = async (words: string) => {
    await waitFor(() => expect(answers.length).toBeGreaterThan(0))
    await act(async () => answers.shift()?.(words))
    await pause(80)
  }

  /** `ms` of sound at `level` on the open mic. */
  const sound = (level: number, ms: number) =>
    act(async () => {
      for (let at = 0; at < ms; at += 20) {
        room.clock += 20
        room.mics.at(-1)?.emitLevel(level, room.clock)
      }
    })

  /** One finished listening take. */
  const say = async (words: string) => {
    recorder.stop.mockResolvedValueOnce({ audio: new Blob(['q']), durationMs: 2_000, heardSpeech: true })
    await act(async () => recorder.start.mock.lastCall?.[0]?.onSilence?.())
    await transcribed(words)
  }

  const replies = async (id: string, words: string) => {
    state.reply = { id, pending: false, text: words }
    playback.play.mockClear()
    hook.rerender({ busy: false })
    await waitFor(() => expect(playback.play).toHaveBeenCalledWith(words))
    if (echoPath) {
      // Both captures carry the reply.
      await act(async () => room.mics.at(-1)?.emitTalk({ talking: false, talkOver: false, uncancelled: false }))
    }

    await sound(0, 1_000)
    playback.stop.mockClear()
  }

  await act(async () => hook.result.current.start())
  await waitFor(() => expect(hook.result.current.status).toBe('listening'))
  await say('Plan my trip to Porto.')
  expect(onSubmit).toHaveBeenCalledTimes(1)
  await waitFor(() => expect(hook.result.current.status).toBe('thinking'))
  onSubmit.mockClear()
  onTranscribeAudio.mockClear()
  await replies('reply-1', text)

  const replyEnds = async () => {
    await act(async () => playback.finish?.())
    await pause(20)
  }

  /** 400 ms of voice, then quiet. */
  const answer = async () => {
    await sound(0.4, 400)
    await sound(0, 500)
  }

  return {
    answer,
    hook,
    onAside,
    onStopWord,
    onSubmit,
    onTranscribeAudio,
    pause,
    replies,
    replyEnds,
    say,
    sound,
    transcribed
  }
}

it.each([
  ['the reply ends before it is transcribed', 'ends'],
  ['the reply ends under it', 'under'],
  ['the user mutes before it is transcribed', 'mute'],
  ['the user mutes and the reply ends', 'mute-ends'],
  ['the user mutes at once, before the sound has settled', 'mute-under'],
  ['nothing else happens', 'plain']
])('a short answer over the last words is sent once when %s', async (_name, when) => {
  const call = await hearing(TRAIN)

  if (when.endsWith('under')) {
    await call.sound(0.4, 400)
    await (when === 'under' ? call.replyEnds() : act(async () => call.hook.result.current.toggleMute()))
    await call.sound(0, 500)
  } else {
    await call.answer()
  }

  if (when === 'mute' || when === 'mute-ends') {
    await act(async () => call.hook.result.current.toggleMute())
  }

  if (when.endsWith('ends')) {
    await call.replyEnds()
  }

  await call.transcribed('Change it.')
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledTimes(1))
  expect(call.onSubmit.mock.lastCall?.[0]).toBe('Change it.')
  await waitFor(() => expect(call.hook.result.current.status).toBe('thinking'))
  await call.pause(100)
  expect(call.onSubmit).toHaveBeenCalledTimes(1)
  expect(call.hook.result.current.muted).toBe(when.startsWith('mute'))

  if (when.startsWith('mute')) {
    // The microphone stays shut.
    expect(room.mics.every(mic => (mic.mic.release as Mock).mock.calls.length > 0)).toBe(true)
  }
})

it('is sent when the user mutes in the moment the loop starts to listen again', async () => {
  const call = await hearing(TRAIN)
  await call.answer()

  // The recorder has started, React has not rendered "listening" yet.
  recorder.start.mockImplementationOnce(async () => {
    void Array.from({ length: 6 })
      .reduce<Promise<void>>(step => step.then(() => undefined), Promise.resolve())
      .then(() => call.hook.result.current.toggleMute())

    return undefined
  })
  await call.replyEnds()
  await waitFor(() => expect(call.hook.result.current.muted).toBe(true))
  await waitFor(() => expect(call.hook.result.current.status).toBe('idle'))
  await call.transcribed('Change it.')
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledTimes(1))
  expect(call.onSubmit.mock.lastCall?.[0]).toBe('Change it.')
})

it('"No." over a reply that says "another" stops it and is sent', async () => {
  const call = await hearing(TRAIN)
  await call.answer()
  await call.transcribed('No.')
  expect(playback.stop).toHaveBeenCalled()
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledTimes(1))
  expect(call.onSubmit.mock.lastCall?.[0]).toBe('No.')
})

it('words the user goes on with after the reply ended follow the short answer on their own', async () => {
  const call = await hearing(TRAIN)
  await call.answer()
  await call.replyEnds()
  await waitFor(() => expect(call.hook.result.current.status).toBe('listening'))
  await act(async () => recorder.start.mock.lastCall?.[0]?.onSpeechStart?.())
  await call.transcribed('Change it.')
  expect(call.onSubmit).not.toHaveBeenCalled()
  await call.say('Make it Friday morning instead.')
  await waitFor(() => expect(call.onAside).toHaveBeenCalledTimes(1))
  await call.pause(150)
  expect(call.onSubmit.mock.calls.map(([text]) => text)).toEqual(['Change it.'])
  expect(call.onAside.mock.calls.map(([text]) => text)).toEqual(['Make it Friday morning instead.'])
})

it('"Stop." said after a short answer that is still being transcribed ends the call and discards it', async () => {
  const call = await hearing(TRAIN)
  await call.answer()
  await call.replyEnds()
  await waitFor(() => expect(call.hook.result.current.status).toBe('listening'))
  await act(async () => recorder.start.mock.lastCall?.[0]?.onSpeechStart?.())
  recorder.stop.mockResolvedValueOnce({ audio: new Blob(['q']), durationMs: 900, heardSpeech: true })
  await act(async () => recorder.start.mock.lastCall?.[0]?.onSilence?.())
  const starts = recorder.start.mock.calls.length
  await call.transcribed('Change it.')
  await call.transcribed('Stop.')
  // Nothing follows it.
  await waitFor(() => expect(recorder.start.mock.calls.length).toBeGreaterThan(starts))
  await act(async () => recorder.start.mock.lastCall?.[0]?.onSilence?.())
  await waitFor(() => expect(call.onStopWord).toHaveBeenCalledTimes(1))
  await call.pause(150)
  expect(call.onSubmit).not.toHaveBeenCalled()
  expect(call.onAside).not.toHaveBeenCalled()
})

it('Mute in the moment after "Stop." does not end the call', async () => {
  const call = await hearing(TRAIN)
  await call.replyEnds()
  await waitFor(() => expect(call.hook.result.current.status).toBe('listening'))
  await call.say('Stop.')
  await waitFor(() => expect(call.hook.result.current.status).toBe('listening'))
  await act(async () => call.hook.result.current.toggleMute())
  await call.pause(50)
  expect(call.onStopWord).not.toHaveBeenCalled()
})

it('muted and unmuted twice while the microphone is slow to open, the rest of the reply can be interrupted', async () => {
  const call = await hearing(TRAIN)
  room.opens = () => new Promise(resolve => void setTimeout(resolve, 60))

  for (let press = 0; press < 4; press += 1) {
    await act(async () => call.hook.result.current.toggleMute())
    await call.pause(5)
  }

  await waitFor(() => expect(room.mics.at(-1)?.mic.release).not.toHaveBeenCalled())
  await call.pause(100)
  await call.sound(0, 1_000)
  await call.answer()
  await call.transcribed('Change it.')
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledTimes(1))
})

it('a microphone that failed to open is opened by the next unmute', async () => {
  const call = await hearing(TRAIN)

  room.opens = async () => {
    room.opens = async () => undefined
    throw new Error('busy')
  }

  for (let press = 0; press < 4; press += 1) {
    await act(async () => call.hook.result.current.toggleMute())
    await call.pause(5)
  }

  await call.sound(0, 1_000)
  await call.answer()
  await call.transcribed('Change it.')
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledTimes(1))
})

it('without the uncancelled capture a slip of the canceller only mutes the reply for a moment', async () => {
  const call = await hearing(TRAIN, undefined, false)
  await call.answer()
  await call.transcribed('book another train')
  expect(playback.stop).not.toHaveBeenCalled()
  expect(call.hook.result.current.status).toBe('speaking')
})

/** A call whose turn waits on `card`, which is being read aloud. */
async function askedAloud(card: Pick<VoicePrompt, 'choices' | 'kind' | 'question'>, speech: string) {
  const prompt: VoicePrompt = { ...card, key: 'card-1', sessionId: 's1' }
  const open: { card: null | VoicePrompt } = { card: null }

  // The store's own rule for what answers a card; only the sending is a stand-in.
  const answer = vi.fn(async (asked: VoicePrompt, words: string) => {
    const takes = asked.kind === 'clarify' || readCardAnswer(asked, words) !== null
    open.card = takes ? null : open.card

    return takes
  })

  const call = await hearing(TRAIN, { answer, pending: () => open.card, readAnswer: readCardAnswer, speech: () => speech })
  await call.replyEnds()
  await waitFor(() => expect(call.hook.result.current.status).toBe('listening'))
  await call.say('Paint the house.')
  await waitFor(() => expect(call.hook.result.current.status).toBe('thinking'))
  call.onSubmit.mockClear()
  open.card = prompt
  await waitFor(() => expect(playback.play).toHaveBeenCalledWith(speech))
  await act(async () => room.mics.at(-1)?.emitTalk({ talking: false, talkOver: false, uncancelled: false }))
  await call.sound(0, 1_000)
  answer.mockClear()

  return { ...call, card: answer }
}

const COLOR = [
  { choices: ['Blue', 'Green'], kind: 'clarify', question: 'Which color?' },
  'Which color? Your options: 1, Blue; 2, Green.'
] as const

const APPROVAL = [
  { choices: [], kind: 'approval', question: 'run rm -rf build' },
  'Hermes wants to run rm -rf build. Should it go ahead? Say yes or no.'
] as const

it.each([
  ['Blue.', COLOR],
  ['2', COLOR],
  ['The second one.', COLOR],
  ['Go ahead.', APPROVAL],
  ['Yes.', APPROVAL],
  ['No.', APPROVAL]
])('"%s" over the card that is read aloud answers it', async (words, [card, speech]) => {
  const call = await askedAloud({ ...card, choices: [...card.choices] }, speech)
  await call.answer()
  await call.transcribed(words)
  await waitFor(() => expect(call.card.mock.calls.map(([, said]) => said)).toEqual([words]))
  expect(call.onAside).not.toHaveBeenCalled()
  expect(call.onSubmit).not.toHaveBeenCalled()
})

const SEND = [
  { choices: ['Cancel', 'Send'], kind: 'clarify', question: 'Send the invoice to Dana?' },
  'Send the invoice to Dana? Your options: 1, Cancel; 2, Send.'
] as const

it('"Cancel." over a card that offers it answers the card; "Goodbye." ends the call', async () => {
  const picked = await askedAloud({ ...SEND[0], choices: [...SEND[0].choices] }, SEND[1])
  await picked.answer()
  await picked.transcribed('Cancel.')
  await waitFor(() => expect(picked.card.mock.calls.map(([, said]) => said)).toEqual(['Cancel.']))
  await picked.pause(150)
  expect(picked.onStopWord).not.toHaveBeenCalled()
  expect(picked.hook.result.current.status).not.toBe('idle')
  cleanup()
  playback.finish?.()

  const ended = await askedAloud({ ...SEND[0], choices: [...SEND[0].choices] }, SEND[1])
  const starts = recorder.start.mock.calls.length
  await ended.answer()
  await ended.transcribed('Goodbye.')
  // Nothing follows it. The turn it stops ends too.
  ended.hook.rerender({ busy: false })
  await waitFor(() => expect(recorder.start.mock.calls.length).toBeGreaterThan(starts))
  await act(async () => recorder.start.mock.lastCall?.[0]?.onSilence?.())
  await waitFor(() => expect(ended.onStopWord).toHaveBeenCalledTimes(1))
  expect(ended.card).not.toHaveBeenCalled()
})

it.each([
  ['Should it go ahead? Say yes or no.', APPROVAL],
  ['it go ahead say yes', APPROVAL],
  ['Your options: 1, Blue; 2, Green.', COLOR],
  ['options one blue', COLOR],
  ["Quick call, you're up.", COLOR]
])('the voice reading the card does not answer it: "%s"', async (words, [card, speech]) => {
  const call = await askedAloud({ ...card, choices: [...card.choices] }, speech)
  await call.answer()
  await call.transcribed(words)
  await call.pause(150)
  expect(call.card).not.toHaveBeenCalled()
  expect(call.onAside).not.toHaveBeenCalled()
})

it('the voice reading an approval gets one chance to be mistaken for a yes, like on main, not several', async () => {
  const call = await askedAloud({ ...APPROVAL[0], choices: [] }, APPROVAL[1])

  // Echo, then more echo that speech-to-text writes down as a yes.
  await call.answer()
  await call.transcribed('go ahead say')
  await call.sound(0, 1_000)
  await call.answer()
  await call.transcribed('Okay.')
  await call.pause(150)
  expect(call.card).not.toHaveBeenCalled()
  expect(playback.stop).not.toHaveBeenCalled()

  // A no still counts.
  await call.sound(0, 1_000)
  await call.answer()
  await call.transcribed('No.')
  await waitFor(() => expect(call.card.mock.calls.map(([, said]) => said)).toEqual(['No.']))
})

it('once the card is read, a yes approves it whatever was misheard before', async () => {
  const call = await askedAloud({ ...APPROVAL[0], choices: [] }, APPROVAL[1])
  await call.answer()
  await call.transcribed('go ahead say')
  await call.sound(0, 1_000)
  await act(async () => playback.finish?.())
  await call.sound(0, 1_000)
  await call.answer()
  await call.sound(0, 1_500)
  await call.transcribed('Yes.')
  await waitFor(() => expect(call.card.mock.calls.map(([, said]) => said)).toEqual(['Yes.']))
})

it('"Wait." then "Yes." over a card: each goes out on its own, and "Yes." answers it', async () => {
  const call = await askedAloud({ ...APPROVAL[0], choices: [] }, APPROVAL[1])
  await call.answer()
  await call.answer()
  await call.sound(0, 300)
  await call.answer()
  await call.transcribed('Wait.')
  await call.transcribed('Yes.')
  await waitFor(() => expect(call.card.mock.calls.map(([, said]) => said)).toEqual(['Wait.', 'Yes.']))
  await call.pause(150)
  expect(call.onAside.mock.calls.map(([said]) => said)).toEqual(['Wait.'])
})

it.each(['book another train', 'tomorrow', 'Subs by www.zeoranger.co.uk'])(
  'the echo of the last words, or a noise, is not sent once the reply ended: "%s"',
  async words => {
    const call = await hearing(TRAIN)
    await call.answer()
    await call.replyEnds()
    await call.transcribed(words)
    await call.pause(100)
    expect(call.onSubmit).not.toHaveBeenCalled()
    expect(call.hook.result.current.status).toBe('listening')
  }
)

it('hanging up before it is transcribed discards it, also for the next call', async () => {
  const call = await hearing(TRAIN)
  await call.answer()
  await act(async () => call.hook.result.current.end())
  await act(async () => call.hook.result.current.start())
  await call.transcribed('Change it.')
  await call.pause(100)
  expect(call.onSubmit).not.toHaveBeenCalled()
})

it.each(['silence', 'hangup'])('shows mic levels only during a confirmed interruption until %s', async end => {
  const call = await hearing(TRAIN)
  const { levelStore } = call.hook.result.current

  await call.sound(0.4, 400)
  expect(levelStore.get()).toBe(0)
  await call.sound(0.4, 1_200)
  expect(levelStore.get()).toBe(0.4)
  await call.sound(0.2, 100)
  expect(levelStore.get()).toBe(0.2)

  if (end === 'hangup') {
    await act(async () => call.hook.result.current.end())
  } else {
    await call.sound(0, 1_400)
    await waitFor(() => expect(call.onTranscribeAudio).toHaveBeenCalledOnce())
  }

  expect(levelStore.get()).toBe(0)
  await call.sound(0.4, 100)
  expect(levelStore.get()).toBe(0)
})

it('nothing said while muted is recorded or sent', async () => {
  const call = await hearing(TRAIN)
  await act(async () => call.hook.result.current.toggleMute())
  await call.answer()
  await call.replyEnds()
  expect(call.onTranscribeAudio).not.toHaveBeenCalled()
  expect(call.onSubmit).not.toHaveBeenCalled()
  expect(room.mics.length).toBe(1)
})

it('a newer reply is read to the end before the short answer goes out', async () => {
  const call = await hearing(TRAIN)

  // A longer interruption while the next turn runs is handed to it; its follow-up answers later.
  await call.sound(0.4, 1_200)
  await call.sound(0, 1_400)
  await call.transcribed('Actually, find me a hotel.')
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledTimes(1))
  await call.pause(20)
  await act(async () => room.mics.at(-1)?.emitTalk({ talking: false, talkOver: false, uncancelled: false }))
  await call.sound(0, 1_000)
  await call.sound(0.4, 1_200)
  await call.sound(0, 1_400)
  await call.transcribed('With a pool, please.')
  await waitFor(() => expect(call.onAside).toHaveBeenCalledTimes(1))
  call.onSubmit.mockClear()
  await call.replies('reply-2', 'I found a hotel near the river.')

  await call.answer()
  await call.replyEnds()
  call.hook.rerender({ busy: true })
  await waitFor(() => expect(call.hook.result.current.status).toBe('thinking'))
  await call.replies('reply-3', 'This one has a pool.')
  await call.transcribed('Change it.')
  await call.pause(100)
  expect(playback.stop).not.toHaveBeenCalled()
  expect(call.onSubmit).not.toHaveBeenCalled()

  await call.replyEnds()
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledTimes(1))
  expect(call.onSubmit.mock.lastCall?.[0]).toBe('Change it.')
})

it.each([
  ['No.', 'Should I book another train now?', true],
  ['No.', 'There is no direct train.', true],
  ['No.', 'Now.', true],
  ['Yes.', 'Yes?', true],
  ['Tuesday.', 'Tuesday?', true],
  ['Art.', 'Start with the party.', true],
  ['Tuesday.', 'Shall we say Tuesday or Wednesday?', true],
  ['Ja.', 'Im Januar ist es kalt.', true],
  ['Rot.', 'Nimm das Brot mit.', true],
  ['Nein, danke.', 'Ich kann einen Tisch für zwei Personen reservieren.', true],
  ['Oui.', 'Je suis inouï, Louis.', true],
  ['Non.', 'Le canon du château tire à midi.', true],
  ['Sí.', 'Es casi imposible, así que espera.', true],
  ['No.', 'La noche es larga.', true],
  ['Sì.', 'Così si arriva alla stazione.', true],
  ['Tre.', 'Prendi il treno con altre persone.', true],
  ['はい。', 'はいけいをみてください。', true],
  ['いいえ。', '次の電車を予約しますか。', true],
  ['京都。', '東京都の天気は晴れです。', true],
  ['不。', '这两个方案不同。', true],
  ['好。', '你好，今天天气很不错。', true],
  ['River.', 'Walk up to the castle for the view over the river.', false],
  ['Der Turm', 'Oben steht der Turm am Fluss.', false],
  ['Le château', 'Visitez le château demain.', false],
  ['電車。', '次の電車は九時に出ます。', false],
  ['天气', '今天天气很好。', false]
])('"%s" over "%s" is the user: %s', (heard, spoken, user) => {
  expect(isDoubtAnswered(heard, spoken)).toBe(user)
})
