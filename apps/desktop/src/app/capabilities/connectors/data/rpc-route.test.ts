// @vitest-environment jsdom
import type { ConnectorsConnectResult } from '@hermes/shared'
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'

import {
  $accountOperations,
  accountOperationFor,
  accountOperationOwner,
  startAccountOperation,
  syncAccountOperation
} from './account-operations'
import { resumeAccountConnect } from './deep-link'
import { useConnectorSwitch } from './mutations'
import { listConnectors } from './rpc'

const requestGatewayForAgent = vi.hoisted(() =>
  vi.fn(async (..._args: unknown[]): Promise<unknown> => ({ connectors: [] }))
)
const activeConnection = vi.hoisted(() => ({ id: null as null | string }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: () => activeConnection.id,
  requestGatewayForAgent
}))

// The window moves to another machine: its socket and its REST/RPC route together.
function selectMachine(id: null | string) {
  activeConnection.id = id
  setApiRequestConnection(id)
}

const snapshot = (opId: string) =>
  ({ deadline_at: 0, op_id: opId, seq: 1, settled: false, targets: [] }) as unknown as ConnectorsConnectResult

afterEach(() => {
  selectMachine(null)
  $accountOperations.set({})
  requestGatewayForAgent.mockReset()
  requestGatewayForAgent.mockImplementation(async () => ({ connectors: [] }))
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
    selectMachine('vps')

    const owner = accountOperationOwner('butler')

    startAccountOperation('butler', ['gmail'], snapshot('op_1'), undefined, '/', owner)
    // The user picks an agent on This device while the browser sign-in is open.
    selectMachine(null)

    await syncAccountOperation('op_1')
    await resumeAccountConnect('op_1', () => undefined)

    expect(routes()).toEqual([
      ['vps', 'butler', 'connectors.operation.status'],
      ['vps', 'butler', 'connectors.operation.wake']
    ])
  })

  it("shows and cancels a sign-in only on its own machine's profile, not another machine's same-named one", () => {
    selectMachine('vps')
    startAccountOperation('default', ['gmail'], snapshot('op_a'), undefined, '/', accountOperationOwner('default'))

    // Machine B's `default` is another agent: A's open sign-in is not its tile's state, nor its Stop waiting.
    selectMachine('laptop')
    expect(accountOperationFor($accountOperations.get(), 'gmail', 'default')).toBeNull()
    expect(
      accountOperationFor($accountOperations.get(), 'gmail', { connectionId: 'laptop', profile: 'default' })
    ).toBeNull()

    selectMachine('vps')
    expect(accountOperationFor($accountOperations.get(), 'gmail', 'default')?.opId).toBe('op_a')
  })

  it('writes a policy change to the machine the click was on when the window moves during its read', async () => {
    selectMachine('vps')
    requestGatewayForAgent.mockImplementation(async (...args: unknown[]) => {
      if (args[2] === 'connectors.policy.get') {
        // The user picks an agent on This device while the rules are being read.
        selectMachine(null)

        return { layers: [{ body: { mode: 'unrestricted' }, kind: 'member', revision: 'r1' }] }
      }

      return { revision: 'r2' }
    })

    const { result } = renderHook(() => useConnectorSwitch('butler'))
    await act(() => result.current.setEnabled('gmail', true))

    expect(routes()).toEqual([
      ['vps', 'butler', 'connectors.policy.get'],
      ['vps', 'butler', 'connectors.policy.set']
    ])
  })
})
