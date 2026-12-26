import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $connection, setSessions } from '@/store/session'

import { actRender, Harness, type HarnessHandle, sessionInfo } from './index-test-utils'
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

// A hidden submit is machine text (an inline preview widget's `hermes.send`, a goal kickoff). It is
// a user turn for the agent; the user never typed it, so it is never run as a command.
describe('usePromptActions hidden submit', () => {
  beforeEach(() => {
    clearSingleFlightSessionResumeState()
    setSessions(() => [sessionInfo()])
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
  })

  afterEach(() => {
    cleanup()
    $connection.set(null)
    vi.restoreAllMocks()
  })

  const submit = async (text: string, options?: { displayKind: 'hidden' }) => {
    const requestGateway = vi.fn(async (_method: string, _params?: unknown) => ({}) as never)
    let handle: HarnessHandle | null = null

    await actRender(
      <Harness
        onReady={h => (handle = h)}
        refreshSessions={vi.fn(async () => undefined)}
        requestGateway={requestGateway}
      />
    )
    await handle!.submitText(text, options)

    return requestGateway.mock.calls.map(([method]) => method)
  }

  it('routes hidden text as prompts but still runs commands typed by the user', async () => {
    for (const text of ['/browser disconnect', '  /new', 'Refresh the chart']) {
      const hidden = await submit(text, { displayKind: 'hidden' })

      expect(hidden).toContain('prompt.submit')
      expect(hidden.filter(method => method !== 'prompt.submit' && !method.startsWith('session.'))).toEqual([])
      cleanup()
    }

    const methods = await submit('/browser disconnect')

    expect(methods).toContain('browser.manage')
    expect(methods).not.toContain('prompt.submit')
  })
})
