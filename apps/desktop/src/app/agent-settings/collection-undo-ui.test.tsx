import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { NotificationStack } from '@/components/notifications'
import type * as HermesApi from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { $agentPlugins, $agentPluginsOwnerKey, $agentPluginsProfile, $agentPluginsStatus } from '@/store/agent-plugins'
import type * as Gateway from '@/store/gateway'
import { clearNotifications } from '@/store/notifications'

import { SettingsOwnerContext } from '../settings/profile-scope'

import { AgentCollectionPage } from './collection-page'
import type { AgentRouteOwner } from './data'

const { read, write, gateway } = vi.hoisted(() => ({
  read: vi.fn<typeof HermesApi.getSkills>(),
  write: vi.fn<typeof HermesApi.setSkillEnabled>(),
  gateway: vi.fn<(...args: unknown[]) => Promise<unknown>>()
}))

vi.mock('@/hermes', async original => ({
  ...(await original<typeof HermesApi>()),
  getSkills: read,
  getToolsets: async (owner: HermesApi.ProfileScope) =>
    (await read(owner)).map(row => ({ ...row, configured: true, label: row.name, tools: [] })),
  setSkillEnabled: write,
  setToolsetEnabled: write
}))
vi.mock('@/store/gateway', async original => ({
  ...(await original<typeof Gateway>()),
  requestGatewayForAgent: gateway
}))
vi.mock('./settings-editor', () => ({ AgentToolKeys: () => null }))
vi.mock('../settings/config-settings', () => ({ ConfigSettings: () => null }))

type Collection = 'skills' | 'actions' | 'plugins'
const owner = { connectionId: 'local', profile: 'workbot' }
const otherOwner = { connectionId: 'remote', profile: 'personal' }
const inventories = new Map<string, Map<string, boolean>>()

function inventory(scope: HermesApi.ProfileScope) {
  if (!scope || typeof scope !== 'object') {
    throw new Error('Expected an explicitly scoped collection request')
  }
  const rows = inventories.get(JSON.stringify(scope))
  if (!rows) {
    throw new Error('Unexpected collection owner')
  }
  return rows
}

const applyWrite: typeof HermesApi.setSkillEnabled = async (name, enabled, scope) => {
  inventory(scope).set(name, enabled)
  return { ok: true, name, enabled }
}

function pluginRows(scope: AgentRouteOwner) {
  return [...inventory(scope)].map(([name, enabled]) => ({
    name,
    key: name,
    description: '',
    source: 'user',
    status: enabled ? 'enabled' : 'disabled',
    version: '1'
  }))
}

function page(collection: Collection, scope = owner) {
  return (
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <SettingsOwnerContext value={scope}>
          <AgentCollectionPage collection={collection} owner={scope} />
        </SettingsOwnerContext>
        <NotificationStack />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

async function expectSwitches(enabled: string[]) {
  await waitFor(() => {
    for (const name of ['alpha', 'beta', 'gamma', 'untouched']) {
      expect(screen.getByRole('switch', { name: new RegExp(`^${name}:`) }).getAttribute('aria-checked')).toBe(
        String(enabled.includes(name))
      )
    }
  })
}

async function clickNotice(label: string) {
  const button = await waitFor(() => {
    const action = screen.getByRole('button', { name: label })
    expect(action.hasAttribute('disabled')).toBe(false)
    return action
  })
  fireEvent.click(button)
}

beforeEach(() => {
  clearNotifications()
  queryClient.clear()
  inventories.clear()
  inventories.set(
    JSON.stringify(owner),
    new Map([
      ['alpha', false],
      ['beta', false],
      ['gamma', false],
      ['untouched', true]
    ])
  )
  inventories.set(
    JSON.stringify(otherOwner),
    new Map([
      ['alpha', false],
      ['beta', true],
      ['gamma', false],
      ['untouched', false]
    ])
  )
  read
    .mockReset()
    .mockImplementation(async scope =>
      [...inventory(scope)].map(([name, enabled]) => ({ name, enabled, category: 'general', description: '' }))
    )
  write.mockReset().mockImplementation(applyWrite)
  gateway.mockReset().mockImplementation(async (connectionId, profile, method, params) => {
    if (
      typeof connectionId !== 'string' ||
      typeof profile !== 'string' ||
      method !== 'plugins.manage' ||
      !params ||
      typeof params !== 'object' ||
      !('action' in params)
    ) {
      throw new Error('Unexpected plugin request')
    }
    const scope = { connectionId, profile }
    expect(params).toHaveProperty('profile', profile)
    if (params.action === 'list') {
      return { plugins: pluginRows(scope) }
    }
    if (
      params.action === 'toggle' &&
      'key' in params &&
      typeof params.key === 'string' &&
      'enable' in params &&
      typeof params.enable === 'boolean'
    ) {
      await write(params.key, params.enable, scope)
      return { ok: true, plugin: pluginRows(scope).find(row => row.key === params.key) }
    }
    throw new Error('Unexpected plugin action')
  })
  $agentPlugins.set([])
  $agentPluginsOwnerKey.set(undefined)
  $agentPluginsProfile.set(undefined)
  $agentPluginsStatus.set('idle')
})

afterEach(() => {
  cleanup()
  clearNotifications()
  queryClient.clear()
  $agentPlugins.set([])
  $agentPluginsOwnerKey.set(undefined)
  $agentPluginsProfile.set(undefined)
  $agentPluginsStatus.set('idle')
})

it.each<Collection>(['skills', 'actions', 'plugins'])(
  'recovers a partially failed %s Undo through the rendered Retry button',
  async collection => {
    render(page(collection))
    await expectSwitches(['untouched'])
    fireEvent.click(screen.getByRole('button', { name: 'Turn all on' }))
    await expectSwitches(['alpha', 'beta', 'gamma', 'untouched'])
    await screen.findByRole('button', { name: 'Undo' })
    write.mockClear().mockImplementationOnce(applyWrite).mockRejectedValueOnce(new Error('gateway disconnected'))

    await clickNotice('Undo')
    await expectSwitches(['beta', 'gamma', 'untouched'])
    expect([...inventory(owner)]).toEqual([
      ['alpha', false],
      ['beta', true],
      ['gamma', true],
      ['untouched', true]
    ])
    expect(write.mock.calls).toEqual([
      ['alpha', false, owner],
      ['beta', false, owner]
    ])
    expect(within(await screen.findByRole('alert')).getByText(/Couldn’t save/)).toBeTruthy()

    write.mockImplementationOnce(applyWrite).mockRejectedValueOnce(new Error('still disconnected'))
    await clickNotice('Retry')
    await waitFor(() => expect(write).toHaveBeenCalledTimes(4))
    await expectSwitches(['beta', 'gamma', 'untouched'])
    await waitFor(() => expect(screen.getAllByRole('alert')).toHaveLength(1))

    await clickNotice('Retry')
    await expectSwitches(['untouched'])
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
    expect([...inventory(owner)]).toEqual([
      ['alpha', false],
      ['beta', false],
      ['gamma', false],
      ['untouched', true]
    ])
    for (const [name, enabled, scope] of write.mock.calls) {
      expect(name).not.toBe('untouched')
      expect(enabled).toBe(false)
      expect(scope).toEqual(owner)
    }
  }
)

it.each<Collection>(['skills', 'actions', 'plugins'])(
  'keeps a failed %s Undo bound to its original owner after changing profile and connection',
  async collection => {
    const view = render(page(collection))
    await expectSwitches(['untouched'])
    fireEvent.click(screen.getByRole('button', { name: 'Turn all on' }))
    await expectSwitches(['alpha', 'beta', 'gamma', 'untouched'])
    await screen.findByRole('button', { name: 'Undo' })
    write.mockClear().mockRejectedValueOnce(new Error('gateway disconnected'))
    await clickNotice('Undo')
    await screen.findByRole('button', { name: 'Retry' })

    view.rerender(page(collection, otherOwner))
    await expectSwitches(['beta'])
    await clickNotice('Retry')
    await waitFor(() => expect([...inventory(owner).values()]).toEqual([false, false, false, true]))
    await expectSwitches(['beta'])
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
    expect([...inventory(otherOwner).values()]).toEqual([false, true, false, false])
    for (const [name, enabled, scope] of write.mock.calls) {
      expect(name).not.toBe('untouched')
      expect(enabled).toBe(false)
      expect(scope).toEqual(owner)
    }
  }
)
