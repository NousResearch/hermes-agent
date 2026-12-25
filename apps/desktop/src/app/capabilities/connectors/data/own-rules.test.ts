// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'
import { $notifications, clearNotifications } from '@/store/notifications'

import type { PortalConnectorRulesBridge } from '../../../../../electron/portal-connector-rules-types'

import { connectorsListQueryKey, connectorsPolicyQueryKey } from './keys'
import { useConnectorSwitch, useConnectorToolsSave } from './mutations'

const gateway = vi.hoisted(() => vi.fn(async (..._args: unknown[]): Promise<unknown> => ({ revision: 'gateway' })))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: gateway
}))

interface Access {
  accounts?: []
  agents?: { id: string }[]
  kind: string
}

const mine: Access = { accounts: [], agents: [{ id: 'inst_1' }], kind: 'access' }
type Rules = PortalConnectorRulesBridge

/** The page as it is once the gateway has said which agent its login names. */
function page(agent: null | { id: string }, access: Access | null = mine) {
  const bridge = {
    portalAgentAccess: { read: vi.fn(async () => access ?? Promise.reject(new Error('down'))) },
    portalConnectorRules: {
      saveTools: vi.fn<Rules['saveTools']>(async () => ({ kind: 'saved', revision: 'r2' })),
      turnAppOn: vi.fn<Rules['turnAppOn']>(async () => ({ kind: 'saved', revision: 'r2' }))
    }
  }

  vi.stubGlobal('hermesDesktop', bridge)
  queryClient.setQueryData(connectorsListQueryKey('default'), { agent, available: true, connectors: [] })

  return bridge
}

const writes = () => gateway.mock.calls.filter(call => call[2] === 'connectors.policy.set').map(call => call[3])

beforeEach(() => gateway.mockClear())
afterEach(() => {
  queryClient.clear()
  clearNotifications()
  vi.unstubAllGlobals()
})

it('saves tools with the person’s login when the gateway’s names one of their agents', async () => {
  const { portalConnectorRules } = page({ id: 'inst_1' })
  const { result } = renderHook(() => useConnectorToolsSave('default', 'gmail', 'r1'))

  expect(await act(() => result.current.onSave(['GMAIL_SEND_EMAIL']))).toBe('saved')
  // The next change builds on the revision the Portal just gave.
  expect(await act(() => result.current.onSave([]))).toBe('saved')
  expect(portalConnectorRules.saveTools.mock.calls).toEqual([
    [{ connector: 'gmail', disabledTools: ['GMAIL_SEND_EMAIL'], expectedRevision: 'r1' }],
    [{ connector: 'gmail', disabledTools: [], expectedRevision: 'r2' }]
  ])
  expect(writes()).toEqual([])
})

it.each([
  ['agent access is off', null, mine, 0],
  ['the agent is someone else’s', { id: 'inst_9' }, mine, 1],
  ['Desktop is signed out', { id: 'inst_1' }, { kind: 'signed-out' }, 1],
  ['the Portal cannot be read', { id: 'inst_1' }, null, 1]
])('leaves the save to the gateway when %s', async (_, agent, access, reads) => {
  const { portalAgentAccess, portalConnectorRules } = page(agent, access)
  const { result } = renderHook(() => useConnectorToolsSave('default', 'gmail', 'r1'))

  expect(await act(() => result.current.onSave([]))).toBe('saved')
  expect(writes()).toEqual([
    expect.objectContaining({
      change: { connector: 'gmail', disabled_tools: [], type: 'tools' },
      expected_revision: 'r1'
    })
  ])
  expect(portalConnectorRules.saveTools).not.toHaveBeenCalled()
  expect(portalAgentAccess.read).toHaveBeenCalledTimes(reads)
})

it('shows someone else’s change on a conflict, and says so when the Portal refuses', async () => {
  const { portalConnectorRules } = page({ id: 'inst_1' })
  const { result } = renderHook(() => useConnectorToolsSave('default', 'gmail', 'r1'))
  const body = { disabled_connectors: [], mode: 'deny', tools: { gmail: ['GMAIL_DELETE'] } }

  portalConnectorRules.saveTools.mockResolvedValueOnce({ kind: 'conflict' })
  gateway.mockResolvedValueOnce({ layers: [{ body, kind: 'member', revision: 'r5' }] })
  expect(await act(() => result.current.onSave([]))).toBe('conflict')
  expect(result.current.theirs).toEqual(['GMAIL_DELETE'])

  portalConnectorRules.saveTools.mockRejectedValueOnce(new Error('refused'))
  expect(await act(() => result.current.onSave([]))).toBe('failed')
  expect($notifications.get()).toHaveLength(1)
  expect(writes()).toEqual([])
})

it('lifts an app that is off for every agent before turning it on for this one', async () => {
  const { portalConnectorRules } = page({ id: 'inst_1' })
  const { result } = renderHook(() => useConnectorSwitch('default'))
  const rules = (off: string[]) => ({
    layers: [{ body: { disabled_connectors: off, mode: 'deny', tools: {} }, kind: 'member', revision: 'r1' }]
  })

  queryClient.setQueryData(connectorsPolicyQueryKey('default'), rules(['gmail']))
  expect(await act(() => result.current.setEnabled('gmail', true))).toEqual({ ok: true })
  expect(portalConnectorRules.turnAppOn).toHaveBeenCalledExactlyOnceWith('gmail')

  queryClient.setQueryData(connectorsPolicyQueryKey('default'), rules([]))
  await act(() => result.current.setEnabled('gmail', false))
  await act(() => result.current.setEnabled('gmail', true))
  expect(portalConnectorRules.turnAppOn).toHaveBeenCalledTimes(1)
  expect(writes()).toMatchObject([
    { change: { enabled: true }, expected_revision: 'r2' },
    { change: { enabled: false } },
    { change: { enabled: true } }
  ])
})
