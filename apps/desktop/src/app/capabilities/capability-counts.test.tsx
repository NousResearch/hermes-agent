import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $pluginRecords } from '@/contrib/plugins-store'
import { $agentPlugins, $agentPluginsOwnerKey, $agentPluginsProfile, $agentPluginsStatus } from '@/store/agent-plugins'
import { $platformsChangeTick } from '@/store/live-sync'
import { $gatewayState } from '@/store/session'

import { SettingsOwnerContext } from '../settings/profile-scope'

import { useConnectorsCount, useMessagingCount, usePluginsCount } from './capability-counts'
import { ConnectorRpcError } from './connectors/data/rpc'

const { request, connectors, config, pluginServers, messaging } = vi.hoisted(() => ({
  request: vi.fn(),
  connectors: { current: {} as Record<string, unknown> },
  config: { current: {} as Record<string, unknown> },
  pluginServers: { current: [] as Record<string, unknown>[] },
  messaging: vi.fn()
}))

vi.mock(import('@/hermes'), async importOriginal => ({
  ...(await importOriginal()),
  getMessagingPlatforms: (...args: unknown[]) => messaging(...args)
}))

vi.mock('../settings/settings-owner-request', () => ({
  useSettingsGatewayRequest: () => Object.assign(request, { ownerKey: '["local","ops"]' })
}))
vi.mock('./connectors/data/queries', () => ({
  useConnectorsListQuery: () => connectors.current,
  usePluginServers: () => pluginServers.current
}))
vi.mock('../hooks/use-config-record', () => ({ useHermesConfigRecord: () => config.current }))

beforeEach(() => {
  $gatewayState.set('open')
  pluginServers.current = []
  messaging.mockReset()
  $platformsChangeTick.set(0)
  $pluginRecords.set({})
})

afterEach(() => {
  // Unmount first: a mounted count would reload into the reset store.
  cleanup()
  request.mockReset()
  $agentPlugins.set([])
  $agentPluginsStatus.set('idle')
  $agentPluginsOwnerKey.set(undefined)
  $agentPluginsProfile.set(undefined)
})

const plugin = (key: string, source: string, status: 'enabled' | 'not enabled') => ({
  name: key,
  key,
  version: '1',
  description: '',
  source,
  status
})

it('an agent whose backend cannot answer settles as failed instead of loading forever, and Retry loads it', async () => {
  request.mockRejectedValueOnce(Object.assign(new Error('profile_parked'), { code: 'profile_parked' }))
  const { result } = renderHook(() => usePluginsCount('ops'))

  await waitFor(() => expect(result.current.failed).toBe(true))
  expect(result.current.value).toBeUndefined()
  expect(request).toHaveBeenCalledTimes(1)

  request.mockResolvedValueOnce({ plugins: [plugin('user/thing', 'user', 'enabled')] })
  act(() => result.current.retry())

  await waitFor(() => expect(result.current.value).toBe(1))
  expect(result.current.failed).toBe(false)
})

it('counts only the plugins the Plugins page lists that are on: never the bundled providers', async () => {
  request.mockResolvedValueOnce({
    plugins: [
      plugin('model-providers/openai', 'bundled', 'enabled'),
      plugin('platforms/telegram', 'bundled', 'enabled'),
      plugin('disk-cleanup', 'bundled', 'not enabled'),
      plugin('security-guidance', 'bundled', 'enabled'),
      plugin('user/linter', 'user', 'enabled')
    ]
  })
  const { result } = renderHook(() => usePluginsCount('ops'))

  await waitFor(() => expect(result.current.value).toBe(2))
})

it('on an agent page, counts the app-wide desktop plugins the page lists alongside its agent plugins', async () => {
  $pluginRecords.set({
    kanban: { id: 'kanban', kind: 'bundled', name: 'Kanban', status: 'loaded' },
    radio: { id: 'radio', kind: 'bundled', name: 'Radio', status: 'disabled' },
    clock: { id: 'clock', kind: 'disk', name: 'Clock', status: 'loaded' }
  })
  request.mockResolvedValueOnce({ plugins: [plugin('user/linter', 'user', 'enabled')] })

  const { result } = renderHook(() => usePluginsCount('ops'), {
    wrapper: ({ children }) => (
      <SettingsOwnerContext.Provider value={{ connectionId: 'local', profile: 'ops' }}>
        {children}
      </SettingsOwnerContext.Provider>
    )
  })

  // One agent plugin + the enabled Kanban and Clock desktop plugins; Radio is off.
  await waitFor(() => expect(result.current.value).toBe(3))
})

it('connectors settle as failed when either read fails, not as an endless skeleton', () => {
  connectors.current = { data: undefined, isError: true, refetch: vi.fn() }
  config.current = { data: { mcp_servers: {} }, isError: false, refetch: vi.fn() }
  const { result, rerender } = renderHook(() => useConnectorsCount('ops'))

  expect(result.current.failed).toBe(true)
  expect(result.current.value).toBeUndefined()

  connectors.current = {
    data: { available: true, connectors: [{ connected: true }, { connected: false }] },
    isError: false,
    refetch: vi.fn()
  }
  rerender()
  expect(result.current).toMatchObject({ failed: false, value: 1 })
})

it('a signed-out account still counts the local connections instead of failing', () => {
  connectors.current = {
    data: undefined,
    error: new ConnectorRpcError('Sign in to use connectors.', 4032, 'NEEDS_NOUS_AUTH'),
    failureCount: 1,
    isError: true,
    refetch: vi.fn()
  }
  config.current = { data: { mcp_servers: { local: { command: 'npx' } } }, isError: false, refetch: vi.fn() }
  const { result } = renderHook(() => useConnectorsCount('ops'))

  expect(result.current).toMatchObject({ failed: false, value: 1 })
})

it('connectors count includes plugin servers, separate hosted/local cards, and disabled installed locals', () => {
  connectors.current = {
    data: {
      available: true,
      connectors: [
        { connector: 'notion', connected: true, enabled: true },
        { connector: 'slack', connected: false, enabled: true }
      ]
    },
    isError: false,
    refetch: vi.fn()
  }
  config.current = {
    data: {
      mcp_servers: {
        // Same name as hosted 'notion' — separate local card once catalog pairing is gone.
        notion: { url: 'https://mcp.notion.com/mcp' },
        // Disabled installed local server — still listed under Connected.
        'paused-local': { command: 'npx', args: ['paused'], enabled: false }
      }
    },
    isError: false,
    refetch: vi.fn()
  }
  pluginServers.current = [{ enabled: true, name: 'meshy', plugin: 'meshy', status: 'ok', target: 'npx meshy' }]
  const { result } = renderHook(() => useConnectorsCount('ops'))

  // hosted notion (1) + local notion (1) + paused-local (1) + meshy plugin (1) = 4
  expect(result.current).toMatchObject({ failed: false, value: 4 })
})

it('counts set-up platforms for the full scope and refreshes on platforms.changed', async () => {
  messaging.mockResolvedValue({ platforms: [{ configured: true }, { configured: false }] })
  const scope = { connectionId: 'remote-a', profile: 'work' }
  const { rerender, result } = renderHook(({ s }) => useMessagingCount(s), { initialProps: { s: scope } })

  await waitFor(() => expect(result.current.value).toBe(1))
  expect(messaging).toHaveBeenCalledWith(scope)

  messaging.mockResolvedValue({ platforms: [{ configured: true }, { configured: true }] })
  act(() => $platformsChangeTick.set($platformsChangeTick.get() + 1))
  await waitFor(() => expect(result.current.value).toBe(2))

  messaging.mockReturnValue(new Promise(() => {}))
  rerender({ s: { connectionId: 'local', profile: 'default' } })
  expect(result.current.value).toBeUndefined()
})
