import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { hermesApiAs } from '@/api/client'
import { transcribeAudio } from '@/hermes'
import { STT_GATE_TIMEOUT_MS } from '@/lib/stt-gate'
import { clearVoiceClientConfigCache, transcribeAudioClientDirect } from '@/lib/voice-client-direct'

import { actRender, Harness, type HarnessHandle } from './prompt-actions-harness'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn(async () => ({ transcript: 'hello there' }))
}))

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApiAs: vi.fn()
}))

// Shared workers may have a partial provider mock from a different test file.
// Exercise the real request and error handling, tracking only the direct call.
vi.mock(import('@/lib/voice-client-direct'), async importOriginal => {
  const provider = await importOriginal()

  return { ...provider, transcribeAudioClientDirect: vi.fn(provider.transcribeAudioClientDirect) }
})

afterEach(() => {
  cleanup()
  clearVoiceClientConfigCache()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.useRealTimers()
  vi.mocked(hermesApiAs).mockReset()
  vi.mocked(transcribeAudio).mockReset()
  vi.mocked(transcribeAudioClientDirect).mockClear()
})

const clip = new Blob(['x'], { type: 'audio/webm' })
const owner = { connectionId: 'remote-1', profile: 'writer' }

function directProvider() {
  vi.mocked(hermesApiAs).mockImplementation(async (_, request) =>
    request.path === '/api/config'
      ? { stt: { enabled: true } }
      : {
          ok: true,
          stt: {
            mode: 'direct',
            wire: 'openai-multipart',
            provider: 'openai',
            base_url: 'https://stt.example.test',
            api_key: 'test-key'
          },
          tts: { mode: 'relay' }
        }
  )
  const post = vi.fn<typeof fetch>()
  vi.stubGlobal('fetch', post)

  return post
}

async function mount(): Promise<HarnessHandle> {
  let handle: HarnessHandle | null = null

  // The harness's app-wide config (the gateway profile) has speech-to-text off.
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={vi.fn(async () => ({}) as never)}
    />
  )

  return handle!
}

it.each(['offline', 'unsupported format', 'server error'])(
  'relays the original M4A once to its recording owner after direct STT fails (%s)',
  async failure => {
    const handle = await mount()
    const post = directProvider()
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    const take = new Blob(['take'], { type: 'audio/mp4a-latm' })

    if (failure === 'offline') {
      post.mockRejectedValue(new TypeError('Failed to fetch private-url'))
    } else {
      post.mockResolvedValue(
        new Response('Invalid file format private-detail', { status: failure === 'server error' ? 503 : 400 })
      )
    }

    await expect(handle.transcribeVoiceAudio(take, owner)).resolves.toBe('hello there')
    expect(post).toHaveBeenCalledTimes(1)
    const form = post.mock.calls[0][1]?.body as FormData
    expect(form.get('file')).toMatchObject({ name: 'recording.m4a' })
    expect(transcribeAudio).toHaveBeenCalledExactlyOnceWith('data:audio/m4a;base64,dGFrZQ==', 'audio/m4a', owner, false)
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('[voice-stt]'))
    expect(JSON.stringify(warn.mock.calls)).not.toMatch(/private-|test-key|dGFrZQ==/)
  }
)

it('keeps the hands-free speech check on both attempts when the direct provider rejects the format', async () => {
  const handle = await mount()
  const post = directProvider()
  post.mockResolvedValueOnce(new Response('Unsupported media type', { status: 415 }))
  vi.mocked(transcribeAudio).mockResolvedValueOnce({ ok: true, transcript: '' })

  await expect(handle.transcribeVoiceAudio(clip, owner, true)).resolves.toBe('')
  expect(transcribeAudioClientDirect).toHaveBeenCalledExactlyOnceWith(clip, owner, true)
  expect(post).toHaveBeenCalledTimes(1)
  expect(transcribeAudio).toHaveBeenCalledExactlyOnceWith('data:audio/webm;base64,eA==', 'audio/webm', owner, true)
})

it('relays once after a direct timeout and surfaces a failed relay', async () => {
  const handle = await mount()
  const post = directProvider()
  post.mockImplementation(
    (_, init) =>
      new Promise((_, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
      })
  )
  vi.mocked(transcribeAudio).mockRejectedValueOnce(new Error('Gateway unavailable'))
  // Leave FileReader's task queue live while advancing the provider deadline.
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  const outcome = expect(handle.transcribeVoiceAudio(clip, owner)).rejects.toThrow('Gateway unavailable')
  await vi.advanceTimersByTimeAsync(60_000)
  await outcome
  expect(post).toHaveBeenCalledTimes(1)
  expect(transcribeAudio).toHaveBeenCalledExactlyOnceWith('data:audio/webm;base64,eA==', 'audio/webm', owner, false)
})

it('keeps the provider rejection and treats silence as a completed take without relaying either', async () => {
  const handle = await mount()
  const post = directProvider()
  post.mockResolvedValueOnce(new Response('Invalid credentials', { status: 401 }))
  post.mockResolvedValueOnce(new Response('Invalid model', { status: 400 }))
  post.mockResolvedValueOnce(new Response('Rate limited', { status: 429 }))
  post.mockResolvedValueOnce(new Response(JSON.stringify({ text: '' })))

  await expect(handle.transcribeVoiceAudio(clip, owner)).rejects.toThrow('HTTP 401')
  await expect(handle.transcribeVoiceAudio(clip, owner)).rejects.toThrow('HTTP 400')
  await expect(handle.transcribeVoiceAudio(clip, owner)).rejects.toThrow('HTTP 429')
  await expect(handle.transcribeVoiceAudio(clip, owner)).resolves.toBe('')
  expect(transcribeAudio).not.toHaveBeenCalled()
})

it('rechecks the same owner before a retry and stops if speech-to-text was switched off', async () => {
  const handle = await mount()
  const post = directProvider()
  post.mockImplementation(async () => {
    vi.mocked(hermesApiAs).mockResolvedValue({ stt: { enabled: false } })
    throw new TypeError('Failed to fetch')
  })

  await expect(handle.transcribeVoiceAudio(clip, owner)).rejects.toThrow('Speech-to-text is disabled')
  expect(hermesApiAs).toHaveBeenLastCalledWith(owner, expect.objectContaining({ path: '/api/config' }))
  expect(transcribeAudio).not.toHaveBeenCalled()
})

it("dictation follows the recording owner's speech-to-text switch, not the app's gateway profile", async () => {
  const handle = await mount()
  const chatAgent = { connectionId: 'local', profile: 'writer' }
  const mutedAgent = { connectionId: 'local', profile: 'quiet' }
  let mutedConfig = { stt: { enabled: false } }

  vi.mocked(hermesApiAs).mockImplementation(async owner =>
    ((owner as typeof chatAgent).profile === 'quiet' ? mutedConfig : { stt: { enabled: true } }) as never
  )

  await expect(handle.transcribeVoiceAudio(clip, chatAgent)).resolves.toBe('hello there')
  expect(transcribeAudio).toHaveBeenCalledWith(expect.any(String), 'audio/webm', chatAgent, false)

  vi.mocked(transcribeAudio).mockClear()
  await expect(handle.transcribeVoiceAudio(clip, mutedAgent)).rejects.toThrow('Speech-to-text is disabled')
  expect(transcribeAudio).not.toHaveBeenCalled()

  // Turned on in that agent's Voice settings: the next take (dictation or Voice Chat) goes through.
  mutedConfig = { stt: { enabled: true } }
  await expect(handle.transcribeVoiceAudio(clip, mutedAgent)).resolves.toBe('hello there')
  expect(hermesApiAs).toHaveBeenCalledWith(mutedAgent, expect.objectContaining({ path: '/api/config' }))
})

it('an agent switched off after an earlier take: a failed re-read refuses before any provider call', async () => {
  const handle = await mount()
  const agent = { connectionId: 'local', profile: 'writer' }

  vi.mocked(hermesApiAs).mockResolvedValueOnce({ stt: { enabled: true } } as never)
  await expect(handle.transcribeVoiceAudio(clip, agent)).resolves.toBe('hello there')

  // The user turns speech-to-text off; this take's config read then fails.
  vi.mocked(transcribeAudio).mockClear()
  vi.mocked(transcribeAudioClientDirect).mockClear()
  vi.mocked(hermesApiAs).mockRejectedValueOnce(new Error('gateway unreachable'))

  await expect(handle.transcribeVoiceAudio(clip, agent)).rejects.toThrow("Couldn't check whether speech-to-text is on")
  expect(transcribeAudioClientDirect).not.toHaveBeenCalled()
  expect(transcribeAudio).not.toHaveBeenCalled()
})

it('a config read that never answers refuses at the short deadline', async () => {
  const handle = await mount()
  vi.useFakeTimers()
  vi.mocked(hermesApiAs).mockReturnValueOnce(new Promise(() => {}) as never)

  const take = handle.transcribeVoiceAudio(clip, { connectionId: 'local', profile: 'writer' })
  const outcome = expect(take).rejects.toThrow("Couldn't check")
  await vi.advanceTimersByTimeAsync(STT_GATE_TIMEOUT_MS)
  await outcome
  expect(transcribeAudioClientDirect).not.toHaveBeenCalled()
})
