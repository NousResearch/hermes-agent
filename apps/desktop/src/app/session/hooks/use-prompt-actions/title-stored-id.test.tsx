import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $sessions, setSessions } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID, sessionInfo } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

describe('usePromptActions /title storedSessionId', () => {
  beforeEach(() => {
    clearSingleFlightSessionResumeState()
    setSessions(() => [sessionInfo({ id: 'stored-title-1', title: 'Old title' })])
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('patches the sidebar row using storedSessionId when it differs from the runtime sessionId', async () => {
    const requestGateway = vi.fn(
      async (method: string) => (method === 'session.title' ? { pending: false, title: 'Renamed chat' } : {}) as never
    )

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        refreshSessions={vi.fn(async () => undefined)}
        requestGateway={requestGateway}
        storedSessionId="stored-title-1"
      />
    )

    await handle!.submitText('/title Renamed chat')

    expect(requestGateway).toHaveBeenCalledWith('session.title', {
      session_id: RUNTIME_SESSION_ID,
      title: 'Renamed chat'
    })
    expect($sessions.get().find(row => row.id === 'stored-title-1')?.title).toBe('Renamed chat')
  })
})
