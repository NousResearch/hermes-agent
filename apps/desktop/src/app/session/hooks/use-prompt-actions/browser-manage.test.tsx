import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $connection, setSessions } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID, sessionInfo } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

vi.mock('@/hermes', () => ({
  attachRequestTimeoutMs: (chars: number) => Math.min(300_000, Math.max(30_000, Math.ceil(chars / 30_000) * 1_000 + 15_000)),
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

describe('usePromptActions /browser connect|disconnect|status', () => {
  beforeEach(() => {
    clearSingleFlightSessionResumeState()
    setSessions(() => [sessionInfo()])
  })

  afterEach(() => {
    cleanup()
    $connection.set(null)
    vi.restoreAllMocks()
  })

  // #134889 TUI-14: on a local connection /browser connect|disconnect go to the gateway as
  // browser.manage (never slash.exec); the gateway owns any refusal.
  it.each([
    ['/browser connect', { action: 'connect', session_id: RUNTIME_SESSION_ID, url: 'http://127.0.0.1:9222' }],
    ['/browser disconnect', { action: 'disconnect', session_id: RUNTIME_SESSION_ID }]
  ])('%s on a local connection is sent as browser.manage', async (text, params) => {
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    const requestGateway = vi.fn(async () => ({ connected: false }) as never)

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        refreshSessions={vi.fn(async () => undefined)}
        requestGateway={requestGateway}
      />
    )

    await handle!.submitText(text)

    expect(requestGateway).toHaveBeenCalledWith('browser.manage', expect.objectContaining(params))
    expect(requestGateway).not.toHaveBeenCalledWith('slash.exec', expect.anything())
  })

  // `status` only reads the gateway's CDP state, so unlike connect/disconnect it runs on
  // remote backends too.
  it('/browser status on a remote connection is sent as browser.manage', async () => {
    $connection.set({ connectionId: 'hermes01', mode: 'remote' } as never)
    const requestGateway = vi.fn(async () => ({ connected: false }) as never)

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        refreshSessions={vi.fn(async () => undefined)}
        requestGateway={requestGateway}
      />
    )

    await handle!.submitText('/browser status')

    expect(requestGateway).toHaveBeenCalledWith('browser.manage', {
      action: 'status',
      session_id: RUNTIME_SESSION_ID
    })
    expect(requestGateway).not.toHaveBeenCalledWith('slash.exec', expect.anything())
  })
})
