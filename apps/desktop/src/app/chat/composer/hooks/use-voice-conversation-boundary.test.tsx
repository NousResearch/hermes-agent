import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { type ChatMessage, collectUnspokenTurnSpeech } from '@/lib/chat-messages'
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
  ownerScoped: (value: unknown) => value ?? {},
  profileScoped: (value: unknown) => value
}))
vi.mock('./use-mic-recorder', () => ({ useMicRecorder: () => ({ handle: mocks.mic, levelStore: { get: () => 0, listen: () => () => {}, set: () => {} } }) }))
vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => vi.fn() }))
vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/i18n', () => ({ useI18n: () => ({ t: { notifications: { voice: {} } } }) }))

class TestAudio extends EventTarget {
  static instances: TestAudio[] = []
  src: string
  constructor(src: string) {
    super()
    this.src = src
    TestAudio.instances.push(this)
  }
  play = vi.fn(async () => undefined)
  pause = vi.fn()
  load = vi.fn()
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
  TestAudio.instances = []
  vi.stubGlobal('Audio', TestAudio)
  vi.stubGlobal(
    'URL',
    class extends URL {
      static createObjectURL = vi.fn(() => 'blob:fixture')
      static revokeObjectURL = vi.fn()
    }
  )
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

      return { ok: true, arrayBuffer: async () => new Uint8Array([1]).buffer }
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
  // The tool call that follows opens a fresh pending bubble holding only the
  // tool row — the shape a real tool-using turn has while the tool runs.
  messages.push({
    id: 'tool',
    role: 'assistant',
    pending: true,
    parts: [{ type: 'tool-call', toolCallId: 'call_1', toolName: 'terminal', args: {}, argsText: '{}' }]
  } as unknown as ChatMessage)
  await act(async () => {
    await vi.advanceTimersByTimeAsync(300)
  })
  expect(inputs).toEqual([narration])
  expect(TestAudio.instances[0].play).toHaveBeenCalledOnce()
  await act(async () => {
    TestAudio.instances[0].dispatchEvent(new Event('ended'))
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
    ({ enabled }) => useVoiceConversation({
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
    ({ busy }) => useVoiceConversation({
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
