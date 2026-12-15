import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { hermesApiAs } from '@/api/client'
import { transcribeAudio } from '@/hermes'
import { rememberSttEnabled } from '@/store/voice-prefs'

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

vi.mock('@/lib/voice-client-direct', () => ({ transcribeAudioClientDirect: vi.fn(async () => null) }))

afterEach(cleanup)

it("dictation follows the recording owner's speech-to-text switch, not the app's gateway profile", async () => {
  let handle: HarnessHandle | null = null

  // The harness's app-wide config (the gateway profile) has speech-to-text off.
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={vi.fn(async () => ({}) as never)}
    />
  )

  const chatAgent = { connectionId: 'local', profile: 'writer' }
  const mutedAgent = { connectionId: 'local', profile: 'quiet' }
  rememberSttEnabled(chatAgent, { stt: { enabled: true } })
  rememberSttEnabled(mutedAgent, { stt: { enabled: false } })
  const clip = new Blob(['x'], { type: 'audio/webm' })
  let mutedConfig = { stt: { enabled: false } }
  vi.mocked(hermesApiAs).mockImplementation(async () => mutedConfig as never)

  await expect(handle!.transcribeVoiceAudio(clip, chatAgent)).resolves.toBe('hello there')
  expect(transcribeAudio).toHaveBeenCalledWith(expect.any(String), 'audio/webm', chatAgent)

  vi.mocked(transcribeAudio).mockClear()
  await expect(handle!.transcribeVoiceAudio(clip, mutedAgent)).rejects.toThrow('Speech-to-text is disabled')
  expect(transcribeAudio).not.toHaveBeenCalled()

  // Turned on in that agent's Voice settings: the next take (dictation or Voice Chat) goes through.
  mutedConfig = { stt: { enabled: true } }
  await expect(handle!.transcribeVoiceAudio(clip, mutedAgent)).resolves.toBe('hello there')
  expect(hermesApiAs).toHaveBeenCalledWith(mutedAgent, { path: '/api/config' })
})
