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
import { $awareness, awarenessFor, refreshAwareness, setWatching } from './awareness'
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
  $awareness.set({})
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

describe("awareness answers stay with the machine that gave them", () => {
  const status = (label: string) => ({
    accounts: [{ key: label, label }],
    digest_at: '08:00',
    quiet_end: '07:00',
    quiet_start: '22:00'
  })

  it("stores machine A's status and clears A's pending switch under A after the window moved to B", async () => {
    let answer!: (value: unknown) => void
    requestGatewayForAgent.mockImplementation(
      async (...args: unknown[]) =>
        args[2] === 'awareness.watch.set' ? new Promise(resolve => (answer = resolve)) : status(`${args[0]}`)
    )
    selectMachine('machine-a')

    const write = setWatching('default', 'mcp:mail', true)
    expect(awarenessFor($awareness.get(), 'default').pending).toEqual(['mcp:mail'])
    selectMachine('machine-b') // the user picks machine B's agent while A answers
    answer({ changed: true, key: 'mcp:mail', label: 'mcp:mail', watching: true })
    await write

    expect(routes()).toEqual([
      ['machine-a', 'default', 'awareness.watch.set'],
      ['machine-a', 'default', 'awareness.status']
    ])
    const machineA = awarenessFor($awareness.get(), { connectionId: 'machine-a', profile: 'default' })
    expect(machineA.pending).toEqual([])
    expect(machineA.status?.accounts.map(row => row.key)).toEqual(['machine-a'])
    // Machine B's same-named profile shows nothing of A's: no pending switch, no status.
    expect(awarenessFor($awareness.get(), 'default')).toMatchObject({ pending: [], status: null })
  })

  it("a status read started on A is never painted as B's", async () => {
    let answer!: (value: unknown) => void
    requestGatewayForAgent.mockImplementation(async () => new Promise(resolve => (answer = resolve)))
    selectMachine('machine-a')

    const read = refreshAwareness('default')
    selectMachine('machine-b')
    answer(status('from-a'))
    await read

    expect(awarenessFor($awareness.get(), 'default').status).toBeNull()
    expect(
      awarenessFor($awareness.get(), { connectionId: 'machine-a', profile: 'default' }).status?.accounts[0].key
    ).toBe('from-a')
  })
})
