import { JsonRpcGatewayClient } from '@hermes/shared'
import { afterEach, expect, test, vi } from 'vitest'

import { HermesGateway, PROFILE_CREATE_TIMEOUT_MS, PROMPT_SUBMIT_REQUEST_TIMEOUT_MS } from '@/hermes'

afterEach(() => {
  vi.restoreAllMocks()
})

const snapshot = { session_id: 's', revision: 1, execution_generation: 2, messages: [], info: {} }
const receipt = { ref: { session_id: 's' }, admission_id: 'a', status: 'queued' }

/** The deadline the socket channel arms for `method` when a caller sends it. */
async function armedTimeout(method: string, params: Record<string, unknown>, timeoutMs?: number) {
  vi.spyOn(Date, 'now').mockReturnValue(1_000)
  vi.spyOn(JsonRpcGatewayClient.prototype, 'connect').mockResolvedValue()
  const armed = new Map<string, number | undefined>()
  vi.spyOn(JsonRpcGatewayClient.prototype, 'request').mockImplementation(async (wire, _params, timeout) => {
    armed.set(wire, timeout)

    return (wire === 'session.resume' ? snapshot : receipt) as never
  })
  const client = new HermesGateway()
  await client.connect('ws://localhost/api/ws?native_dial=fixture&ticket=fixture')

  try {
    await client.request(method, params, timeoutMs)
  } finally {
    client.close()
  }

  return armed.get(method)
}

// Bot Mode's New Bot / Duplicate and the Bot Chat kickoff send these with no timeout of their own.
test.each([
  ['profiles.create', { name: 'inbox-triage' }, PROFILE_CREATE_TIMEOUT_MS],
  ['prompt.submit', { session_id: 's', submission_id: 'one', text: 'hello' }, PROMPT_SUBMIT_REQUEST_TIMEOUT_MS]
])('%s without a caller timeout waits its method budget, not the 30 s default', async (method, params, budget) => {
  expect(await armedTimeout(method, params)).toBe(budget)
})

test('a caller timeout still wins over the method budget', async () => {
  expect(await armedTimeout('profiles.create', { name: 'inbox-triage' }, 5_000)).toBe(5_000)
})
