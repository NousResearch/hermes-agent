import { beforeEach, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { $voiceOutput } from '../app/voiceReadAloud.js'

// The shared owner never speaks a local session's reply, so the TUI asks the backend speaker
// (voice.tts) to read each finished reply while voice mode and speech output are on.

const harness = (isCanonical: boolean) => {
  const rpc = vi.fn(async (_method: string, _params?: unknown) => ({ status: 'speaking' }))

  const ctx = {
    composer: { setInput: vi.fn() },
    gateway: { gw: { isCanonical, request: vi.fn(async () => null) }, rpc },
    session: { colsRef: { current: 80 }, newSession: vi.fn() },
    submission: { submitRef: { current: vi.fn() } },
    system: { sys: vi.fn() },
    transcript: { appendMessage: vi.fn(), panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
  } as any

  const complete = (text: string) =>
    createGatewayEventHandler(ctx)({ payload: { text }, session_id: 'owner', type: 'message.complete' } as any)

  return { complete, spoken: () => rpc.mock.calls.filter(([m]) => m === 'voice.tts').map(([, p]) => p) }
}

beforeEach(() => {
  resetUiState()
  patchUiState({ sid: 'owner' })
})

it('reads a finished reply aloud on the shared gateway only while voice mode and speech output are on', () => {
  const shared = harness(true)

  $voiceOutput.set({ enabled: true, tts: false })
  shared.complete('Not read: speech output is off.')
  $voiceOutput.set({ enabled: false, tts: true })
  shared.complete('Not read: voice mode is off.')
  $voiceOutput.set({ enabled: true, tts: true })
  shared.complete('The capital of France is Paris.')

  expect(shared.spoken()).toEqual([{ text: 'The capital of France is Paris.' }])

  // The sidecar speaks inside its own turn; asking it again would read every reply twice.
  const sidecar = harness(false)

  sidecar.complete('Spoken by the sidecar turn itself.')
  expect(sidecar.spoken()).toEqual([])
})
