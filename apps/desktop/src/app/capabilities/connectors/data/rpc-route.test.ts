import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'

import { listConnectors } from './rpc'

const requestGatewayForAgent = vi.hoisted(() => vi.fn(async () => ({ connectors: [] })))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent
}))

afterEach(() => {
  setApiRequestConnection(null)
  requestGatewayForAgent.mockClear()
})

const routes = () => requestGatewayForAgent.mock.calls.map(call => (call as unknown[]).slice(0, 2))

describe("connector calls reach the agent's own machine", () => {
  it('asks the active remote agent on its machine, not on This device', async () => {
    // The window is on another machine's agent (picked in the sidebar): a bare profile is that agent.
    setApiRequestConnection('vps')

    await listConnectors('butler')

    expect(routes()).toEqual([['vps', 'butler']])
  })

  it('keeps an explicit pick on the machine it names, This device included', async () => {
    setApiRequestConnection('vps')

    await listConnectors({ connectionId: 'local', profile: 'default' })

    expect(routes()).toEqual([['local', 'default']])
  })
})
