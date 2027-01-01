import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { type ChatMessage, collectUnspokenTurnSpeech } from '@/lib/chat-messages'
import { fakeGainParam } from '@/lib/pcm-player.fixture'
import { stopVoicePlayback } from '@/lib/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { useVoiceConversation } from './use-voice-conversation'

const mocks = vi.hoisted(() => ({
  config: vi.fn(),
  mic: {
    cancel: vi.fn(),
    start: vi.fn(async (): Promise<void> => undefined),
    stop: vi.fn(async () => ({
      audio: new Blob(['fixture']),
      heardSpeech: true,
      durationMs: 900
    }))
  }
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getApiRequestConnection: () => null,
  getApiRequestProfile: () => null,
  hermesApi: mocks.config,
  speakText: vi.fn()
}))
vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  // The conversation probes voice-config for its owner (live-STT capability).
  hermesApiAs: (_owner: unknown, request: unknown) => mocks.config(request),
  ownerScoped: (value: unknown) => value ?? {},
  profileScoped: (value: unknown) => value
}))
vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({ handle: mocks.mic, levelStore: { get: () => 0, listen: () => () => {}, set: () => {} } })
}))
vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => vi.fn() }))
vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/i18n', () => ({ useI18n: () => ({ t: { notifications: { voice: {} } } }) }))

class TestAudioContext {
  static instances: TestAudioContext[] = []
  currentTime = 0
  destination = {}
  state = 'running'
  started: number[] = []
  sampleRate: number
  constructor(options?: { sampleRate?: number }) {
    this.sampleRate = options?.sampleRate ?? 48_000
    TestAudioContext.instances.push(this)
  }
  close = vi.fn(async () => undefined)
  resume = vi.fn(async () => undefined)
  createBuffer = vi.fn((_channels: number, length: number, rate: number) => ({
    duration: Math.max(1, length / rate),
    getChannelData: () => new Float32Array(length)
  }))
  decodeAudioData = vi.fn(async () => ({ duration: 1 }))
  createGain = vi.fn(() => ({ connect: vi.fn(), gain: fakeGainParam() }))
  createBufferSource = vi.fn(() => ({
    buffer: null as unknown,
    connect: vi.fn(),
    start: vi.fn((at: number) => this.started.push(at)),
    stop: vi.fn()
  }))
}

afterEach(() => {
  $autoSpeakReplies.set(false)
  cleanup()
  stopVoicePlayback()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

it('speaks a sealed narration while busy and keeps the session open for the final reply', async () => {
  // This test drives the TTS playback path, gated by the read-aloud toggle
  // (#44263); opt in like the app does when replies are spoken.
  $autoSpeakReplies.set(true)
  vi.useFakeTimers()
  TestAudioContext.instances = []
  vi.stubGlobal('AudioContext', TestAudioContext)
  mocks.config.mockResolvedValue({
    ok: true,
    stt: { mode: 'relay' },
    tts: {
      mode: 'direct',
      wire: 'openai-speech',
      provider: 'openai',
      base_url: 'https://tts.invalid/v1',
      api_key: 'fixture-only',
      model: 'tts-fixture',
      voice: 'fixture',
      speed: null
    }
  })
  const inputs: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (_url: string, options: RequestInit) => {
      inputs.push(JSON.parse(options.body as string).input)

      // Ends on a zero sample: no fade-out is scheduled after it.
      return { ok: true, arrayBuffer: async () => new Uint8Array([1, 0, 0, 0]).buffer }
    })
  )
  const narration = 'Let me check the live state of the branch.'
  const answer = 'The branch is clean and the check is complete.'
  const messages: ChatMessage[] = []

  const hook = renderHook(
    ({ busy }) =>
      useVoiceConversation({
        busy,
        enabled: true,
        consumePendingResponse: vi.fn(),
        onSubmit: vi.fn(async () => {
          hook.rerender({ busy: true })
        }),
        onTranscribeAudio: async () => 'Check the branch',
        pendingResponse: () => collectUnspokenTurnSpeech(messages, null)
      }),
    { initialProps: { busy: false } }
  )

  await act(async () => {
    await hook.result.current.start()
  })
  await act(async () => {
    hook.result.current.stopTurn()
  })
  messages.push({ id: 'narration', role: 'assistant', pending: true, parts: [{ type: 'text', text: narration }] })
  hook.rerender({ busy: true })
  await act(async () => {
    await vi.advanceTimersByTimeAsync(300)
  })
  expect(inputs).toEqual([])
  messages[0].pending = false
  await act(async () => {
    await vi.advanceTimersByTimeAsync(300)
  })
  expect(inputs).toEqual([narration])
  expect(TestAudioContext.instances[0].started).toHaveLength(1)
  // The narration's audio drains; the session stays open for the final reply.
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1_500)
  })
  expect(mocks.mic.start).toHaveBeenCalledTimes(1)
  messages.push({ id: 'answer', role: 'assistant', pending: false, parts: [{ type: 'text', text: answer }] })
  hook.rerender({ busy: false })
  await act(async () => {
    await vi.advanceTimersByTimeAsync(300)
  })
  expect(inputs).toEqual([narration, answer])
})

it.each(['end', 'mute', 'disable'] as const)('keeps late detector readiness from reviving %s', async boundary => {
  const ready = Promise.withResolvers<void>()
  mocks.mic.start.mockImplementationOnce(() => ready.promise)
  const onFatalError = vi.fn()

  const hook = renderHook(
    ({ enabled }) =>
      useVoiceConversation({
        enabled,
        busy: false,
        consumePendingResponse: vi.fn(),
        onSubmit: vi.fn(),
        onTranscribeAudio: async () => 'hello',
        pendingResponse: () => null,
        onFatalError
      }),
    { initialProps: { enabled: true } }
  )

  let starting!: Promise<void>
  await act(async () => {
    starting = hook.result.current.start()
    await Promise.resolve()
  })
  expect(hook.result.current.status).toBe('idle')
  await act(async () => {
    if (boundary === 'end') {
      await hook.result.current.end()
    } else if (boundary === 'mute') {
      hook.result.current.toggleMute()
    } else {
      hook.rerender({ enabled: false })
    }
  })
  await act(async () => {
    ready.resolve()
    await starting
  })

  expect(hook.result.current.status).toBe('idle')
  expect(onFatalError).not.toHaveBeenCalled()
})

it('resumes listening after a busy turn interrupts detector startup', async () => {
  const ready = Promise.withResolvers<void>()
  mocks.mic.start.mockImplementationOnce(() => ready.promise)

  const hook = renderHook(
    ({ busy }) =>
      useVoiceConversation({
        busy,
        enabled: true,
        consumePendingResponse: vi.fn(),
        onSubmit: vi.fn(),
        onTranscribeAudio: async () => 'hello',
        pendingResponse: () => null
      }),
    { initialProps: { busy: false } }
  )

  let starting!: Promise<void>
  await act(async () => {
    starting = hook.result.current.start()
    await Promise.resolve()
  })
  hook.rerender({ busy: true })
  await act(async () => {
    ready.resolve()
    await starting
  })
  expect(hook.result.current.status).toBe('idle')

  await act(async () => hook.rerender({ busy: false }))
  expect(hook.result.current.status).toBe('listening')
})
