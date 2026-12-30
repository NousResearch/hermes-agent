import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, type Mock, vi } from 'vitest'

import type { fakeSharedMic as FakeSharedMic } from '@/test/fake-shared-mic'

import type { MicRecorderOptions, MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'
import { isDoubtAnswered } from './voice-conversation-heard'

// A short answer over a reply on speakers, through the real hook and the real barge monitor. The
// microphone, playback and speech-to-text are stand-ins driven by hand.

type Mic = ReturnType<typeof FakeSharedMic>

const room = vi.hoisted(() => ({ clock: 0, mics: [] as Mic[] }))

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

const recorder = {
  cancel: vi.fn(),
  start: vi.fn(async (_options?: MicRecorderOptions) => undefined),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => null)
}

vi.mock('./use-mic-recorder', async () => {
  const { fakeSharedMic } = await import('@/test/fake-shared-mic')

  return {
    openSharedMic: async () => {
      const mic = fakeSharedMic({ audioTimeMs: () => room.clock })
      room.mics.push(mic)

      return mic.mic
    },
    useMicRecorder: () => ({ handle: recorder, levelStore: { get: () => 0, listen: () => () => {}, set: () => {} } })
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
  room.clock = 0
  room.mics.length = 0
  recorder.stop.mockResolvedValue(null)
})

afterEach(() => {
  cleanup()
  playback.finish?.()
  vi.unstubAllGlobals()
})

/** A call whose reply `text` is being read over speakers. */
async function hearing(text: string) {
  const state = { reply: null as { id: string; pending: boolean; text: string } | null }
  const turn = { begins: () => undefined as void }
  // A sent message makes the agent busy, as in the app.
  const onSubmit = vi.fn(async (_text: string) => turn.begins())
  const onAside = vi.fn(async () => true)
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
        pendingResponse: () => state.reply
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
    // Both captures carry the reply: there is an echo path.
    await act(async () => room.mics.at(-1)?.emitTalk({ talking: false, talkOver: false, uncancelled: false }))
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

  return { answer, hook, onAside, onSubmit, onTranscribeAudio, pause, replies, replyEnds, say, sound, transcribed }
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

it('words the user goes on with after the reply ended follow the short answer in one message', async () => {
  const call = await hearing(TRAIN)
  await call.answer()
  await call.replyEnds()
  await waitFor(() => expect(call.hook.result.current.status).toBe('listening'))
  await act(async () => recorder.start.mock.lastCall?.[0]?.onSpeechStart?.())
  await call.transcribed('Change it.')
  expect(call.onSubmit).not.toHaveBeenCalled()
  await call.say('Make it Friday morning instead.')
  await waitFor(() => expect(call.onSubmit).toHaveBeenCalledTimes(1))
  expect(call.onSubmit.mock.lastCall?.[0]).toBe('Change it. Make it Friday morning instead.')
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
