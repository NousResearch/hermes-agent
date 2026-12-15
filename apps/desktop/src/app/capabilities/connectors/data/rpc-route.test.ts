import type { ConnectorsConnectResult } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'

import { $accountOperations, startAccountOperation, syncAccountOperation } from './account-operations'
import { resumeAccountConnect } from './deep-link'
import { connectorOwner, listConnectors } from './rpc'

const requestGatewayForAgent = vi.hoisted(() => vi.fn(async () => ({ connectors: [] })))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent
}))

afterEach(() => {
  setApiRequestConnection(null)
  $accountOperations.set({})
  requestGatewayForAgent.mockClear()
})

const routes = () => requestGatewayForAgent.mock.calls.map(call => (call as unknown[]).slice(0, 3))

describe("connector calls reach the agent's own machine", () => {
  it('asks the active remote agent on its machine, not on This device', async () => {
    // The window is on another machine's agent (picked in the sidebar): a bare profile is that agent.
    setApiRequestConnection('vps')

    await listConnectors('butler')

    expect(routes()).toEqual([['vps', 'butler', 'connectors.list']])
  })

  it('keeps a started sign-in on the machine it started on after the window moves', async () => {
    setApiRequestConnection('vps')

    const snapshot = { deadline_at: 0, op_id: 'op_1', seq: 1, settled: false, targets: [] }
    const owner = connectorOwner('butler')

    startAccountOperation('butler', ['gmail'], snapshot as unknown as ConnectorsConnectResult, undefined, '/', owner)
    // The user picks an agent on This device while the browser sign-in is open.
    setApiRequestConnection(null)

    await syncAccountOperation('op_1')
    await resumeAccountConnect('op_1', () => undefined)

    expect(routes()).toEqual([
      ['vps', 'butler', 'connectors.operation.status'],
      ['vps', 'butler', 'connectors.operation.wake']
    ])
  })
})
