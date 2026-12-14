import { afterEach, describe, expect, it, vi } from 'vitest'

const { REQUEST } = vi.hoisted(() => ({ REQUEST: vi.fn(async (..._args: unknown[]) => ({})) }))

vi.mock('@/store/gateway', () => ({ requestGatewayForAgent: (...args: unknown[]) => REQUEST(...args) }))

import { connectorChecks, runConnectorCheck, runConnectorDraft } from './rpc'

const deadline = () => REQUEST.mock.calls.at(-1)?.[4]

afterEach(() => REQUEST.mockClear())

describe('access check deadlines', () => {
  it('waits for a whole draft (one hosted read, then the model) and for a whole check', async () => {
    const request = { connection_id: 'ca_home', item: 'm1', slug: 'gmail', tool: 'GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID' }

    await connectorChecks('default', 'gmail')
    const listing = deadline() as number
    await runConnectorCheck('default', request)
    const check = deadline() as number
    await runConnectorDraft('default', request)
    const draft = deadline() as number

    // The gateway allows a hosted read 60 s and the drafting model another 60 s.
    expect(check).toBeGreaterThan(60_000)
    expect(draft).toBeGreaterThan(120_000)
    expect(listing).toBeLessThan(check)
  })
})
