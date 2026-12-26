import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { hermesApiAs } from '@/api/client'
import { transcribeAudio } from '@/hermes'
import { STT_GATE_TIMEOUT_MS } from '@/lib/stt-gate'
import { transcribeAudioClientDirect } from '@/lib/voice-client-direct'

import { actRender, Harness, type HarnessHandle } from './prompt-actions-harness'

vi.mock('@/hermes', () => ({
  attachRequestTimeoutMs: (chars: number) => Math.min(300_000, Math.max(30_000, Math.ceil(chars / 30_000) * 1_000 + 15_000)),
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

vi.mock('@/lib/voice-client-direct', () => ({ transcribeAudioClientDirect: vi.fn(async () => null) }))

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.mocked(transcribeAudio).mockClear()
  vi.mocked(transcribeAudioClientDirect).mockClear()
})

const clip = new Blob(['x'], { type: 'audio/webm' })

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

it("dictation follows the recording owner's speech-to-text switch, not the app's gateway profile", async () => {
  const handle = await mount()
  const chatAgent = { connectionId: 'local', profile: 'writer' }
  const mutedAgent = { connectionId: 'local', profile: 'quiet' }
  let mutedConfig = { stt: { enabled: false } }

  vi.mocked(hermesApiAs).mockImplementation(async owner =>
    ((owner as typeof chatAgent).profile === 'quiet' ? mutedConfig : { stt: { enabled: true } }) as never
  )

  await expect(handle.transcribeVoiceAudio(clip, chatAgent)).resolves.toBe('hello there')
  expect(transcribeAudio).toHaveBeenCalledWith(expect.any(String), 'audio/webm', chatAgent)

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
