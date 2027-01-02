import { JsonRpcGatewayError } from '@hermes/shared'
import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { actRender, Harness, type HarnessHandle } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

afterEach(cleanup)

it.each(['/debug', '/review it', '/probe-skill go', '/btw hi', '/bg hi'])(
  "%s prints the gateway's sentence, not its reason code (#153927)",
  async command => {
    const detail = 'It runs in the telegram chat that owns this session, not from this viewer'
    const seeds: Record<string, unknown>[] = []

    const requestGateway = vi.fn(async (method: string) => {
      if (['slash.exec', 'command.dispatch', 'prompt.btw', 'prompt.background'].includes(method)) {
        throw new JsonRpcGatewayError('unsupported_command', { data: { detail, reason: 'unsupported_command' } })
      }

      return {} as never
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        onSeedState={state => seeds.push(state)}
        refreshSessions={async () => undefined}
        requestGateway={requestGateway}
      />
    )
    await handle!.submitText(command)

    const shown = JSON.stringify(seeds)
    expect(shown).toContain(detail)
    expect(shown).not.toContain('unsupported_command')
  }
)

it('a refused /model says why, not the reason code of the command.dispatch fallback', async () => {
  const detail = 'The local model server is turned off. Start it from the Hermes desktop app'
  const seeds: Record<string, unknown>[] = []

  const requestGateway = vi.fn(async (method: string) => {
    if (method === 'slash.exec') {
      throw new JsonRpcGatewayError('model_resolution_failed', { data: { detail, reason: 'model_resolution_failed' } })
    }

    if (method === 'command.dispatch') {
      throw new JsonRpcGatewayError('unsupported_command', { data: { reason: 'unsupported_command' } })
    }

    return {} as never
  })

  let handle: HarnessHandle | null = null
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      onSeedState={state => seeds.push(state)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
    />
  )
  await handle!.submitText('/model second-local-model')

  const shown = JSON.stringify(seeds)
  expect(shown).toContain(detail)
  expect(shown).not.toContain('unsupported_command')
})

// The composer runs a typed /restart itself. This path serves the queue, plugins and `/restart now`.
it.each(['/restart', '/restart now'])(
  '%s that was not typed as the whole message restarts nothing (#172261)',
  async command => {
    const seeds: Record<string, unknown>[] = []
    const requestGateway = vi.fn(async (_method: string) => ({}) as never)

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        onSeedState={state => seeds.push(state)}
        refreshSessions={async () => undefined}
        requestGateway={requestGateway}
      />
    )
    await handle!.submitText(command, { fromQueue: true })

    expect(JSON.stringify(seeds)).toContain('Nothing was restarted')
    expect(requestGateway.mock.calls.map(([method]) => method)).not.toContain('slash.exec')
  }
)
