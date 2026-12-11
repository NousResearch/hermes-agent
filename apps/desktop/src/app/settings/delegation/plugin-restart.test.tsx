import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DelegationRouting } from '@/api/delegation'
import type { HermesApiRequest } from '@/global'
import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import {
  clearAgentPluginRestartRequired,
  clearAgentPluginRestartsForConnectionSwitch
} from '@/store/agent-plugin-restart'
import {
  $agentPlugins,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  $agentPluginsStatus,
  type GatewayRequest,
  toggleAgentPlugin
} from '@/store/agent-plugins'
import { $notifications } from '@/store/notifications'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'

import { DelegationRoutingSection } from './routing-section'

const requestGateway = vi.fn()
const runGatewayRestart = vi.fn(async () => true)

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway })
}))

vi.mock('@/store/system-actions', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  runGatewayRestart: (...args: unknown[]) => runGatewayRestart(...(args as []))
}))

let routing: DelegationRouting

beforeEach(() => {
  queryClient.clear()
  $shellChoice.set(true)
  $settingsScopeOverride.set('work')
  clearAgentPluginRestartRequired()
  $notifications.set([])
  $agentPlugins.set([
    {
      description: 'Advanced delegation backends',
      key: 'advanced-delegation',
      name: 'advanced-delegation',
      source: 'git',
      status: 'disabled',
      version: '1.0.0'
    }
  ])
  $agentPluginsProfile.set('work')
  $agentPluginsOwnerKey.set(undefined)
  $agentPluginsStatus.set('ready')
  requestGateway.mockReset()
  runGatewayRestart.mockReset()
  runGatewayRestart.mockResolvedValue(true)

  routing = {
    configured: 'default',
    blocked_reason: null,
    backends: [{ name: 'default', label: 'default', description: '', available: true, reason: '', builtin: true }],
    model_map: { options: [], default: null },
    profile_routes: { profiles: [], default: null },
    profiles: ['default', 'work']
  }

  window.hermesDesktop = {
    ...window.hermesDesktop,
    api: async (request: HermesApiRequest) => {
      if (request.path === '/api/delegation/routing') {
        return structuredClone(routing)
      }

      if (request.path.startsWith('/api/model/options')) {
        return { providers: [] }
      }

      throw new Error('404: Not Found')
    }
  } as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $settingsScopeOverride.set(null)
  clearAgentPluginRestartRequired()
  $notifications.set([])
  queryClient.clear()
})

describe('DelegationRoutingSection plugin restart-required flow (HADESK-215)', () => {
  it.each([
    { label: 'Portal Redesign', redesigned: true, restartBtn: 'Restart Hermes' },
    { label: 'Classic', redesigned: false, restartBtn: 'Restart gateway' }
  ])(
    'offers $restartBtn and warning toast after turning on Advanced Delegation returns restart_required: true ($label)',
    async ({ redesigned, restartBtn }) => {
      $shellChoice.set(redesigned)
      requestGateway.mockImplementation(async (_method: string, params?: Record<string, unknown>) => {
        if (params?.action === 'toggle') {
          return {
            ok: true,
            unchanged: false,
            restart_required: true,
            gateway_reloaded: false,
            plugin: {
              description: 'Advanced delegation backends',
              key: 'advanced-delegation',
              name: 'advanced-delegation',
              source: 'git',
              status: 'enabled',
              version: '1.0.0'
            }
          }
        }

        return { plugins: $agentPlugins.get() }
      })

      render(
        <I18nProvider>
          <QueryClientProvider client={queryClient}>
            <DelegationRoutingSection scope="work" />
          </QueryClientProvider>
        </I18nProvider>
      )

      fireEvent.click(await screen.findByRole('button', { name: 'Turn on' }))

      await screen.findByText('Advanced Delegation is on, but Hermes has not loaded it yet. Restart Hermes to finish.')
      const restartButton = await screen.findByRole('button', { name: restartBtn })
      expect($notifications.get().some(n => n.kind === 'warning' && n.message.includes('Restart Hermes'))).toBe(true)

      fireEvent.click(restartButton)

      await waitFor(() => expect(runGatewayRestart).toHaveBeenCalledWith('work'))
    }
  )

  it('raises no restart toast when the Turn on reply lands after the gateway connection was torn down', async () => {
    let reply: (value: unknown) => void = () => undefined

    requestGateway.mockImplementation((_method: string, params?: Record<string, unknown>) =>
      params?.action === 'toggle'
        ? new Promise(resolve => {
            reply = resolve
          })
        : Promise.resolve({ plugins: $agentPlugins.get() })
    )

    render(
      <I18nProvider>
        <QueryClientProvider client={queryClient}>
          <DelegationRoutingSection scope="work" />
        </QueryClientProvider>
      </I18nProvider>
    )

    fireEvent.click(await screen.findByRole('button', { name: 'Turn on' }))
    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'toggle' }))
    )

    clearAgentPluginRestartsForConnectionSwitch()
    await act(async () => {
      reply({ ok: true, restart_required: true, plugin: { ...$agentPlugins.get()[0], status: 'enabled' } })
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect($notifications.get().some(n => n.kind === 'warning')).toBe(false)
  })

  it('raises no restart toast from a stale Turn on reply when a newer toggle already marked the restart', async () => {
    let reply: (value: unknown) => void = () => undefined

    requestGateway.mockImplementation((_method: string, params?: Record<string, unknown>) =>
      params?.action === 'toggle'
        ? new Promise(resolve => {
            reply = resolve
          })
        : Promise.resolve({ plugins: $agentPlugins.get() })
    )

    render(
      <I18nProvider>
        <QueryClientProvider client={queryClient}>
          <DelegationRoutingSection scope="work" />
        </QueryClientProvider>
      </I18nProvider>
    )

    fireEvent.click(await screen.findByRole('button', { name: 'Turn on' }))
    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'toggle' }))
    )

    const enabled = { ...$agentPlugins.get()[0], status: 'enabled' }

    clearAgentPluginRestartsForConnectionSwitch()
    const fresh = Object.assign(async () => ({ ok: true, restart_required: true, plugin: enabled }), {
      ownerKey: undefined
    })
    await toggleAgentPlugin(fresh as unknown as GatewayRequest, 'advanced-delegation', true, 'Failed', 'work')

    await act(async () => {
      reply({ ok: true, restart_required: true, plugin: enabled })
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect($notifications.get().some(n => n.kind === 'warning')).toBe(false)
  })

  it('offers Restart Hermes inside the blocked banner when Advanced Delegation is enabled but not loaded', async () => {
    routing = {
      ...routing,
      configured: 'model_map',
      blocked_reason: "Delegation backend 'model_map' is not registered"
    }
    $agentPlugins.set([
      {
        description: 'Advanced delegation backends',
        key: 'advanced-delegation',
        name: 'advanced-delegation',
        source: 'git',
        status: 'enabled',
        version: '1.0.0'
      }
    ])

    render(
      <I18nProvider>
        <QueryClientProvider client={queryClient}>
          <DelegationRoutingSection scope="work" />
        </QueryClientProvider>
      </I18nProvider>
    )

    await screen.findByText(
      'Subagents will not start until Hermes loads Advanced Delegation. Restart Hermes to finish.'
    )
    fireEvent.click(screen.getByRole('button', { name: 'Restart Hermes' }))

    await waitFor(() => expect(runGatewayRestart).toHaveBeenCalledWith('work'))
  })
})
