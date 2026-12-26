// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'
import { $notifications, clearNotifications } from '@/store/notifications'

import type { PortalConnectorRulesBridge } from '../../../../../electron/portal-connector-rules-types'

import { connectorsListQueryKey, connectorsPolicyQueryKey } from './keys'
import { useConnectorSwitch, useConnectorToolsSave, useDisconnectAccount, useRenameAccount } from './mutations'

type Rules = PortalConnectorRulesBridge
type Agent = null | { id: string }

const gateway = vi.hoisted(() => vi.fn<(...args: unknown[]) => Promise<unknown>>())

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: gateway
}))

const memberRules = (body: { disabled_connectors: string[]; tools: Record<string, string[]> }, revision: string) => ({
  layers: [{ body: { ...body, mode: 'deny' }, kind: 'member', revision }]
})

const refused = () => new JsonRpcGatewayError('refused', { code: 4030, data: { reason: 'FORBIDDEN_SCOPE' } })

function page(now: Agent) {
  const portalConnectorRules = {
    removeAccount: vi.fn<NonNullable<Rules['removeAccount']>>(async () => ({ kind: 'removed' })),
    renameAccount: vi.fn<NonNullable<Rules['renameAccount']>>(async ({ alias }) => ({ alias, kind: 'renamed' })),
    saveTools: vi.fn<Rules['saveTools']>(async () => ({ kind: 'saved', revision: 'r2' })),
    turnAppOn: vi.fn<Rules['turnAppOn']>(async () => ({ kind: 'saved', revision: 'r2' }))
  }

  gateway.mockImplementation(async (...[, , method, params]) => {
    switch (method) {
      case 'connectors.list':
        return { agent: now, available: true, connectors: [] }
      case 'connectors.policy.get':
        return memberRules({ disabled_connectors: [], tools: { gmail: ['GMAIL_DELETE'] } }, 'r5')
      case 'connectors.policy.set':
        return now && JSON.stringify(params).includes('disabled_tools')
          ? Promise.reject(refused())
          : { revision: 'gateway' }
      case 'connectors.accounts.remove':
        return now ? Promise.reject(refused()) : { status: 'removed' }
      case 'connectors.accounts.rename':
        return now ? Promise.reject(refused()) : { alias: (params as { alias: string }).alias }
    }
  })
  vi.stubGlobal('hermesDesktop', { portalConnectorRules })
  queryClient.setQueryData(connectorsListQueryKey('default'), { agent: now, available: true, connectors: [] })

  return portalConnectorRules
}

const calls = () => gateway.mock.calls.map(call => String(call[2]))
const toolsSaver = () => renderHook(() => useConnectorToolsSave('default', 'gmail', 'r1')).result

beforeEach(() => gateway.mockReset())
afterEach(() => {
  queryClient.clear()
  clearNotifications()
  vi.unstubAllGlobals()
})

it('saves tools with the person’s login directly (0 extra gateway RTTs) when cached agent is named', async () => {
  const rules = page({ id: 'inst_1' })
  const saver = toolsSaver()

  expect(await act(() => saver.current.onSave(['GMAIL_SEND_EMAIL']))).toBe('saved')
  expect(await act(() => saver.current.onSave([]))).toBe('saved')
  const change = { agentId: 'inst_1', connector: 'gmail' }
  expect(rules.saveTools.mock.calls).toEqual([
    [{ ...change, disabledTools: ['GMAIL_SEND_EMAIL'], expectedRevision: 'r1' }],
    [{ ...change, disabledTools: [], expectedRevision: 'r2' }]
  ])
  expect(calls()).toEqual([])
})

it('saves through the gateway, asking nothing else, when its login names no agent', async () => {
  const rules = page(null)
  const saver = toolsSaver()

  expect(await act(() => saver.current.onSave([]))).toBe('saved')
  expect(calls()).toEqual(['connectors.policy.set'])
  expect(rules.saveTools).not.toHaveBeenCalled()
})

it.each([
  ['names no agent yet', { id: 'inst_1' }, null, 'person'],
  ['still names an agent although limits are off', null, { id: 'inst_1' }, 'gateway']
])('saves with the right login when the list on the page %s', async (_, now, listed, by) => {
  const rules = page(now)
  const saver = toolsSaver()

  if (by === 'gateway') {
    rules.saveTools.mockResolvedValueOnce({ kind: 'not-yours' })
  }
  queryClient.setQueryData(connectorsListQueryKey('default'), { agent: listed, available: true, connectors: [] })
  expect(await act(() => saver.current.onSave([]))).toBe('saved')
  expect(rules.saveTools.mock.calls.map(([{ agentId }]) => agentId)).toEqual(['inst_1'])
})

it('shows someone else’s change on a conflict, and says so when nothing was saved', async () => {
  const rules = page({ id: 'inst_1' })
  const saver = toolsSaver()

  rules.saveTools.mockResolvedValueOnce({ kind: 'conflict' })
  expect(await act(() => saver.current.onSave([]))).toBe('conflict')
  expect(saver.current.theirs).toEqual(['GMAIL_DELETE'])

  rules.saveTools.mockResolvedValueOnce({ kind: 'not-yours' })
  expect(await act(() => saver.current.onSave([]))).toBe('failed')
  expect($notifications.get()).not.toEqual([])

  const wrapped = "Error invoking remote method 'hermes:portal': Error: Too many tries. Try again in 45s."
  clearNotifications()
  rules.saveTools.mockRejectedValueOnce(new Error(wrapped))
  expect(await act(() => saver.current.onSave([]))).toBe('failed')
  expect(JSON.stringify($notifications.get())).toContain('Too many tries. Try again in 45s.')
  expect(JSON.stringify($notifications.get())).not.toContain('invoking')
  expect(calls()).not.toContain('connectors.policy.set')
})

const cachedRules = (off: string[]) =>
  queryClient.setQueryData(
    connectorsPolicyQueryKey('default'),
    memberRules({ disabled_connectors: off, tools: {} }, 'r1')
  )

const appSwitches = () => gateway.mock.calls.filter(call => call[2] === 'connectors.policy.set').map(call => call[3])

it('lifts an app with the cached memberLayer (skipping policy GET) before turning it on for this agent', async () => {
  const rules = page({ id: 'inst_1' })
  const { result } = renderHook(() => useConnectorSwitch('default'))

  cachedRules(['gmail'])
  expect(await act(() => result.current.setEnabled('gmail', true))).toEqual({ ok: true })
  expect(rules.turnAppOn).toHaveBeenCalledExactlyOnceWith({
    agentId: 'inst_1',
    connector: 'gmail',
    memberLayer: { disabledConnectors: ['gmail'], mode: 'deny', revision: 'r1' }
  })
  expect(appSwitches()).toMatchObject([{ change: { enabled: true }, expected_revision: 'r2' }])

  cachedRules([])
  await act(() => result.current.setEnabled('gmail', false))
  await act(() => result.current.setEnabled('gmail', true))
  expect(rules.turnAppOn).toHaveBeenCalledTimes(1)
})

it('routes Desktop Remove and Rename account through the human Portal client when agent limits are active', async () => {
  const rules = page({ id: 'inst_1' })
  const disconnect = renderHook(() => useDisconnectAccount('default')).result
  const rename = renderHook(() => useRenameAccount('default')).result

  expect(await act(() => disconnect.current.disconnect('conn_1'))).toEqual({ ok: true })
  expect(rules.removeAccount).toHaveBeenCalledWith({ agentId: 'inst_1', connectionId: 'conn_1' })

  expect(await act(() => rename.current.rename('conn_1', 'work'))).toEqual({ ok: true })
  expect(rules.renameAccount).toHaveBeenCalledWith({ agentId: 'inst_1', alias: 'work', connectionId: 'conn_1' })

  rules.renameAccount.mockResolvedValueOnce({ kind: 'alias-taken' })
  const taken = await act(() => rename.current.rename('conn_1', 'dup'))
  expect(taken).toMatchObject({ ok: false, error: { reason: 'ALIAS_TAKEN' } })
  expect(calls()).toEqual([])
})
