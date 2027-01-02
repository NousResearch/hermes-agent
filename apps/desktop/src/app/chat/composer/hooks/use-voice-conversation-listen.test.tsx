import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SharedMic } from '@/lib/voice-shared-mic'
import { recentVoiceTurnTimings } from '@/lib/voice-timing'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import type { MicRecorderOptions } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

// The listening half of Voice Chat: one capture graph for the whole
// conversation, live STT per spoken turn, and the batch clip as the fallback.

const micHandle = vi.hoisted(() => ({
  cancel: vi.fn(),
  start: vi.fn(async (_options?: unknown): Promise<void> => undefined),
  stop: vi.fn()
}))

const sharedMics = vi.hoisted(() => ({ opened: [] as SharedMic[] }))

const live = vi.hoisted(() => ({
  config: { stt: { mode: 'relay', streaming_conversation: true }, tts: { mode: 'relay' } } as unknown,
  sessions: [] as {
    chunks: ArrayBuffer[]
    partial?: (text: string) => void
    purpose?: string
    final: Promise<string>
  }[],
  final: async () => 'what time is it in Tokyo?'
}))

vi.mock('./use-mic-recorder', async () => {
  const { fakeSharedMic: make } = await import('@/test/fake-shared-mic')

  return {
    openSharedMic: async () => {
      const preRoll = [new Int16Array([7]).buffer]
      const mic = make({ preRoll: () => preRoll }).mic
      sharedMics.opened.push(mic)

      return mic
    },
    useMicRecorder: () => ({
      handle: micHandle,
      levelStore: { get: () => 0, listen: () => () => {}, set: () => {} },
      recording: false
    })
  }
})

vi.mock('@/lib/voice-client-direct', () => ({
  directTtsConfig: async () => null,
  fetchVoiceClientConfigFor: async () => live.config
}))

vi.mock('@/lib/voice-stream', () => ({
  openDictationStream: async (_owner: unknown, _rate: number, onPartial: (text: string) => void, purpose: string) => {
    const session = { chunks: [] as ArrayBuffer[], final: live.final(), partial: onPartial, purpose }
    live.sessions.push(session)

    return {
      cancel: vi.fn(),
      pushAudio: (chunk: ArrayBuffer) => session.chunks.push(chunk),
      stop: () => session.final
    }
  }
}))

vi.mock('@/lib/stt-lease', () => ({ syncSttLease: async () => undefined, VOICE_INPUT_LEASE: 'lease' }))
vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => () => undefined }))
vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: vi.fn(async (_text: string, options?: { onFirstAudio?: () => void }) => {
    options?.onFirstAudio?.()

    return true
  }),
  startSpeechStream: vi.fn(async () => null),
  stopVoicePlayback: vi.fn(),
  takeVoicePlaybackInterrupted: vi.fn(() => true)
}))
vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/i18n', () => ({ useI18n: () => ({ t: { notifications: { voice: {} } } }) }))
vi.mock('../scope', () => ({ useComposerScope: () => ({ connectionId: undefined, profile: undefined }) }))
vi.mock('@/hermes', () => ({ resolveOwnerNow: () => ({ connectionId: 'local', profile: 'default' }) }))

function lastStartOptions(): MicRecorderOptions {
  return micHandle.start.mock.calls.at(-1)?.[0] as MicRecorderOptions
}

function renderConversation(onTranscribeAudio = vi.fn(async () => 'from the clip')) {
  const onSubmit = vi.fn()

  const hook = renderHook(() =>
    useVoiceConversation({
      busy: false,
      consumePendingResponse: () => undefined,
      enabled: true,
      onSubmit,
      onTranscribeAudio,
      pendingResponse: () => null
    })
  )

  return { hook, onSubmit, onTranscribeAudio }
}

/** Speak one turn into the current take and let it endpoint. */
async function speakTurn(partial?: string) {
  const options = lastStartOptions()

  act(() => options.onSpeechStart?.())
  options.onPcm?.(new Int16Array([1, 2]).buffer)

  if (partial !== undefined) {
    act(() => live.sessions.at(-1)?.partial?.(partial))
  }

  micHandle.stop.mockResolvedValueOnce({ audio: new Blob(['clip']), durationMs: 900, heardSpeech: true })
  await act(async () => options.onSilence?.())
}

describe('useVoiceConversation listening', () => {
  beforeEach(() => {
    sharedMics.opened.length = 0
    live.sessions.length = 0
    live.config = { stt: { mode: 'relay', streaming_conversation: true }, tts: { mode: 'relay' } }
    live.final = async () => 'what time is it in Tokyo?'
    micHandle.start.mockClear()
    micHandle.stop.mockReset()
  })

  afterEach(cleanup)

  it('keeps one capture graph for every turn and releases it at End', async () => {
    const { hook } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    await speakTurn()

    // The turn ends without a spoken reply: the loop re-arms on the same graph.
    await waitFor(() => expect(micHandle.start).toHaveBeenCalledTimes(2))
    expect(sharedMics.opened).toHaveLength(1)

    // Mute sends no audio: the graph is released and reopened on unmute.
    act(() => {
      hook.result.current.toggleMute()
    })
    await waitFor(() => expect(sharedMics.opened[0].release).toHaveBeenCalledOnce())
    await waitFor(() => expect(hook.result.current.status).toBe('idle'))
    act(() => {
      hook.result.current.toggleMute()
    })
    await waitFor(() => expect(sharedMics.opened).toHaveLength(2))
    await act(async () => {
      await hook.result.current.end()
    })

    expect(sharedMics.opened[1].release).toHaveBeenCalledOnce()
    expect(micHandle.start.mock.calls.every(([options]) => (options as MicRecorderOptions).mic)).toBe(true)
  })

  it('muting right after a question still sends it, then closes the mic (#173407)', async () => {
    const { hook, onSubmit } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    act(() => lastStartOptions().onSpeechStart?.())
    micHandle.stop.mockResolvedValueOnce({ audio: new Blob(['clip']), durationMs: 900, heardSpeech: true })
    await act(async () => hook.result.current.toggleMute())

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('what time is it in Tokyo?'))
    expect(sharedMics.opened[0].release).toHaveBeenCalled()
    expect(hook.result.current.muted).toBe(true)
  })

  it.each([
    ['Subs by www.zeoranger.co.uk', false],
    ['www.microsoft.com', false],
    ['yes', true],
    ['Stop that.', true]
  ])('a 0.4 s noise transcribed as "%s" is a turn: %s (#165406)', async (transcript, sent) => {
    live.config = { stt: { mode: 'relay' }, tts: { mode: 'relay' } }
    const { hook, onSubmit, onTranscribeAudio } = renderConversation()
    onTranscribeAudio.mockResolvedValue(transcript)

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    act(() => lastStartOptions().onSpeechStart?.())
    micHandle.stop.mockResolvedValueOnce({ audio: new Blob(['x']), durationMs: 1_700, heardSpeech: true, soundMs: 400 })
    await act(async () => lastStartOptions().onSilence?.())

    await waitFor(() => expect(onTranscribeAudio).toHaveBeenCalled())
    await (sent
      ? waitFor(() => expect(onSubmit).toHaveBeenCalledWith(transcript))
      : waitFor(() => expect(micHandle.start).toHaveBeenCalledTimes(2)))
    expect(onSubmit).toHaveBeenCalledTimes(sent ? 1 : 0)
  })

  it('submits the live transcript, streamed from speech onset with the pre-roll, without batch STT', async () => {
    const { hook, onSubmit, onTranscribeAudio } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    await speakTurn('what time is it in')
    expect(hook.result.current.liveTranscript.get()).toBe('')

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('what time is it in Tokyo?'))
    expect(onTranscribeAudio).not.toHaveBeenCalled()
    expect(live.sessions[0].purpose).toBe('conversation')
    expect(live.sessions[0].chunks.map(chunk => Array.from(new Int16Array(chunk)))).toEqual([[7], [1, 2]])
    expect(recentVoiceTurnTimings().at(-1)).toMatchObject({ stt: 'stream' })
  })

  it('logs one timing line per turn carrying both the listening and the speaking stages', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    let reply: null | { id: string; pending: boolean; text: string } = null
    $autoSpeakReplies.set(true)

    const hook = renderHook(() =>
      useVoiceConversation({
        busy: false,
        consumePendingResponse: () => {
          reply = null
        },
        enabled: true,
        onSubmit: () => {
          reply = { id: 'reply-1', pending: false, text: 'It is noon in Tokyo.' }
        },
        onTranscribeAudio: async () => 'from the clip',
        pendingResponse: () => reply
      })
    )

    try {
      await act(async () => {
        await hook.result.current.start()
      })
      await waitFor(() => expect(hook.result.current.status).toBe('listening'))
      await speakTurn('what time is it in')
      // The reply played and the loop listens again.
      await waitFor(() => expect(micHandle.start).toHaveBeenCalledTimes(2))
      await act(async () => {
        await hook.result.current.end()
      })

      const lines = warn.mock.calls.map(([line]) => String(line)).filter(line => line.startsWith('[voice-timing] '))

      expect(lines).toHaveLength(1)

      for (const field of [
        'stt=stream',
        'hold=',
        'speech_end=0ms',
        'stt_final=',
        'submit=',
        'first_text_delta=',
        'first_audio_play=',
        'playback_end='
      ]) {
        expect(lines[0]).toContain(field)
      }
    } finally {
      $autoSpeakReplies.set(false)
      warn.mockRestore()
    }
  })

  it('exposes the partial transcript while the user speaks and adapts the hold to it', async () => {
    const { hook } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    const options = lastStartOptions()
    const hold = options.silenceMs as () => number

    act(() => options.onSpeechStart?.())
    act(() => live.sessions[0].partial?.('what time is it and'))
    expect(hook.result.current.liveTranscript.get()).toBe('what time is it and')
    expect(hold()).toBe(1_400)
    act(() => live.sessions[0].partial?.('What time is it in Tokyo?'))
    expect(hold()).toBe(600)
  })

  it.each([
    ['the socket fails', async () => Promise.reject(new Error('socket closed'))],
    ['the final transcript is empty', async () => '']
  ])('falls back to the recorded clip when %s', async (_case, final) => {
    live.final = final
    const { hook, onSubmit, onTranscribeAudio } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    await speakTurn()

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('from the clip'))
    expect(onTranscribeAudio).toHaveBeenCalledOnce()
  })

  it('records batch STT when the owner has no live wire', async () => {
    live.config = { stt: { mode: 'relay', streaming: true }, tts: { mode: 'relay' } }
    const { hook, onSubmit } = renderConversation()

    await act(async () => {
      await hook.result.current.start()
    })
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    await speakTurn()

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('from the clip'))
    expect(live.sessions).toHaveLength(0)
    expect(lastStartOptions().silenceMs).toBeTypeOf('function')
  })
})
