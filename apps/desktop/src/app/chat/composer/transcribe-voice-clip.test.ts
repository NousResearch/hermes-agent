import { afterEach, expect, it, vi } from 'vitest'

import { hermesApiAs } from '@/api/client'
import { transcribeAudio } from '@/hermes'
import { STT_GATE_TIMEOUT_MS } from '@/lib/stt-gate'
import { fetchVoiceClientConfigFor, transcribeAudioClientDirect } from '@/lib/voice-client-direct'

import { transcribeVoiceClip } from './transcribe-voice-clip'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  transcribeAudio: vi.fn(async () => ({ transcript: 'from the relay' }))
}))
vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApi: vi.fn(),
  hermesApiAs: vi.fn()
}))
vi.mock('@/app/session/hooks/use-prompt-actions/utils', () => ({
  blobToDataUrl: async () => 'data:audio/webm;base64,'
}))
vi.mock('@/lib/voice-client-direct', () => ({
  DirectSttError: Error,
  fetchVoiceClientConfigFor: vi.fn(async () => null),
  transcribeAudioClientDirect: vi.fn(async () => 'from the provider')
}))

const clip = new Blob(['x'], { type: 'audio/webm' })
const tileAgent = { connectionId: 'remote-1', profile: 'quiet' }

afterEach(() => {
  vi.useRealTimers()
  vi.clearAllMocks()
})

// A session tile or a plugin's text field: the same per-agent gate as the composer.
it("a tile's take follows its agent's speech-to-text switch before the client-direct call", async () => {
  vi.mocked(hermesApiAs).mockResolvedValueOnce({ stt: { enabled: false } })
  await expect(transcribeVoiceClip(clip, tileAgent)).rejects.toThrow('Speech-to-text is disabled')
  expect(hermesApiAs).toHaveBeenCalledWith(tileAgent, expect.objectContaining({ path: '/api/config' }))
  expect(transcribeAudioClientDirect).not.toHaveBeenCalled()
  expect(transcribeAudio).not.toHaveBeenCalled()

  vi.mocked(hermesApiAs).mockResolvedValueOnce({ stt: { enabled: true } })
  await expect(transcribeVoiceClip(clip, tileAgent)).resolves.toBe('from the provider')
})

it("a tile's take refuses when its agent's config read fails or stalls", async () => {
  vi.mocked(hermesApiAs).mockRejectedValueOnce(new Error('offline'))
  await expect(transcribeVoiceClip(clip, tileAgent)).rejects.toThrow("Couldn't check")

  vi.useFakeTimers()
  vi.mocked(hermesApiAs).mockReturnValueOnce(new Promise(() => {}))
  const outcome = expect(transcribeVoiceClip(clip, tileAgent)).rejects.toThrow("Couldn't check")
  await vi.advanceTimersByTimeAsync(STT_GATE_TIMEOUT_MS)
  await outcome
  expect(transcribeAudioClientDirect).not.toHaveBeenCalled()
})

// OpenAI and Mistral cut or refuse a take over their length limit, and only the gateway splits it. Any other
// server may be one that only this machine can reach.
it.each([
  ['openai', 'https://api.openai.com/v1', 'gpt-4o-transcribe', 'up', 'from the relay'],
  ['openai', 'https://api.openai.com/v1', 'gpt-4o-transcribe', 'down', 'from the provider'],
  ['openai', 'https://api.openai.com/v1', 'gpt-transcribe', 'up', 'from the provider'],
  ['openai', 'http://192.168.1.20:8000/v1', 'whisper-1', 'up', 'from the provider'],
  ['groq', 'https://api.groq.com/openai/v1', 'whisper-large-v3-turbo', 'up', 'from the provider']
])('a 20 minute take with %s at %s, %s, its way out of the gateway %s, comes %s', async (...row) => {
  const [provider, base_url, model, gateway, expected] = row
  const take = new Blob([new Uint8Array(20 * 240_000)], { type: 'audio/webm' })
  vi.mocked(hermesApiAs).mockResolvedValue({ stt: { enabled: true } })
  vi.mocked(fetchVoiceClientConfigFor).mockResolvedValue({
    stt: { base_url, mode: 'direct', model, provider }
  } as never)

  if (gateway === 'down') {
    vi.mocked(transcribeAudio).mockRejectedValueOnce(new Error('400: {"detail":"Connection error"}'))
  }

  await expect(transcribeVoiceClip(take, tileAgent)).resolves.toBe(expected)
})
