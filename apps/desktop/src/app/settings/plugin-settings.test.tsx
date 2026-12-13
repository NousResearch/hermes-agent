import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { type ReactNode, useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createPluginContext } from '@/contrib/plugin'
import { type PluginSettingsRoute, resolvePluginSettingsTarget } from '@/contrib/settings-pages'
import type { HermesApiRequest } from '@/global'
import { queryClient } from '@/lib/query-client'
import { $agentPlugins, $agentPluginsStatus, type AgentPluginRow } from '@/store/agent-plugins'
import { $settingsScopeOverride } from '@/store/settings-scope'

import { agentSettingsSubpageHref } from '../agent-settings/settings-routes'
import { OverlayNav } from '../overlays/overlay-split-layout'

import { AdvancedDelegationSettingsPage } from './delegation/plugin-page'
import { DelegationRoutingSection } from './delegation/routing-section'
import { pluginSettingsNavChildren, PluginSettingsPane, usePluginSettingsEntries } from './plugin-settings'
import { SettingsOwnerContext } from './profile-scope'

const notesRow: AgentPluginRow = {
  description: 'Daily notes',
  key: 'notes',
  name: 'notes',
  settings_schema: [{ description: '', key: 'region', label: 'Region', required: false, type: 'string', value: 'us' }],
  source: 'user',
  status: 'enabled',
  version: '1.0.0'
}

async function defaultGateway(method: string, params?: Record<string, unknown>): Promise<unknown> {
  if (method === 'plugins.manage' && params?.action === 'list') {
    return { plugins: [notesRow] }
  }

  if (method === 'plugins.manage' && params?.action === 'settings') {
    return { ok: true, plugin: notesRow }
  }

  return {}
}

const requestGateway = vi.fn(defaultGateway)

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway })
}))

const Icon = () => null

function Harness() {
  const entries = usePluginSettingsEntries()
  const [route, setRoute] = useState<null | PluginSettingsRoute>(null)
  const target = resolvePluginSettingsTarget(entries, route)
  const open = setRoute

  return (
    <>
      <OverlayNav
        groups={[
          {
            active: true,
            children: pluginSettingsNavChildren(entries, target, open),
            icon: Icon,
            id: 'plugins',
            label: 'Plugins',
            onSelect: () => open(null)
          }
        ]}
      />
      <PluginSettingsPane entries={entries} onOpen={open} target={target} />
    </>
  )
}

const railItem = (id: string) => document.querySelector<HTMLButtonElement>(`[data-tour="nav-${id}"]`)

describe('Settings ▸ Plugins', () => {
  const disposers: Array<() => void> = []

  beforeEach(() => {
    $agentPlugins.set([])
    $agentPluginsStatus.set('idle')
    requestGateway.mockClear()
    requestGateway.mockImplementation(defaultGateway)
  })

  afterEach(() => {
    cleanup()
    disposers.splice(0).forEach(dispose => dispose())
  })

  it('lists every plugin with settings and walks into a sub-page, WoW-AddOns style', async () => {
    const ctx = createPluginContext('weather', dispose => disposers.push(dispose))

    ctx.registerSettingsPage({
      children: [
        { id: 'units', render: () => <p>Units content</p>, title: 'Units' },
        { id: 'alerts', render: () => <p>Alerts content</p>, title: 'Alerts' }
      ],
      id: 'main',
      render: () => <p>Weather home</p>,
      title: 'Weather'
    })

    render(<Harness />)

    // The automatic config_schema page arrives with the agent plugin list.
    await waitFor(() => expect(railItem('plugins:agent:notes')).toBeTruthy())
    expect(railItem('plugins:desktop:weather:main')?.textContent).toBe('Weather')
    // Sub-pages stay folded until their plugin is selected.
    expect(railItem('plugins:desktop:weather:main:units')).toBeNull()

    fireEvent.click(railItem('plugins:desktop:weather:main')!)
    expect(screen.getByText('Weather home')).toBeTruthy()
    expect(railItem('plugins:desktop:weather:main:alerts')?.textContent).toBe('Alerts')

    fireEvent.click(railItem('plugins:desktop:weather:main:units')!)
    expect(screen.getByText('Units content')).toBeTruthy()
    expect(screen.queryByText('Weather home')).toBeNull()
  })

  it('renders a config_schema page that saves through plugins.manage settings', async () => {
    render(<Harness />)

    await waitFor(() => expect(railItem('plugins:agent:notes')).toBeTruthy())
    fireEvent.click(railItem('plugins:agent:notes')!)

    const region = screen.getByLabelText(/Region/) as HTMLInputElement
    const saveButton = screen.getByRole('button', { name: 'Save settings' }) as HTMLButtonElement

    expect(region.value).toBe('us')
    // The page action sits on the heading row above the fields, disabled until an edit.
    expect(saveButton.compareDocumentPosition(region) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(saveButton.disabled).toBe(true)
    fireEvent.change(region, { target: { value: 'eu' } })
    expect(saveButton.disabled).toBe(false)
    fireEvent.click(saveButton)

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('plugins.manage', {
        action: 'settings',
        key: 'notes',
        // Scoped to the Settings profile selector (the active profile here).
        profile: 'default',
        values: { region: 'eu' }
      })
    )
  })

  it('drops a disabled plugin’s page from the list', async () => {
    const ctx = createPluginContext('weather', dispose => disposers.push(dispose))

    ctx.registerSettingsPage({ id: 'main', render: () => <p>Weather home</p>, title: 'Weather' })
    render(<Harness />)
    expect(railItem('plugins:desktop:weather:main')).toBeTruthy()

    // Disable = the loader runs every tracked disposer.
    disposers.splice(0).forEach(dispose => dispose())
    await waitFor(() => expect(railItem('plugins:desktop:weather:main')).toBeNull())
  })

  const delegationRow: AgentPluginRow = {
    description: 'Two extra delegation modes',
    key: 'advanced-delegation',
    name: 'advanced-delegation',
    source: 'user',
    status: 'disabled',
    version: '1.2.1'
  }

  /** The plugin listed beside notes, and a routing API whose reads / writes the test inspects.
   *  `routing: false` = a backend older than the endpoint (404); `modelRoutes` makes that mode pickable. */
  function mountDelegation({ modelRoutes = false, routing = true }: { modelRoutes?: boolean; routing?: boolean } = {}) {
    const routingCalls: HermesApiRequest[] = []

    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'list' ? { plugins: [notesRow, delegationRow] } : {}
    )
    queryClient.clear()
    const bridge = window.hermesDesktop
    disposers.push(() => {
      window.hermesDesktop = bridge
      $settingsScopeOverride.set(null)
      queryClient.clear()
    })
    window.hermesDesktop = {
      ...window.hermesDesktop,
      api: async (request: HermesApiRequest) => {
        if (routing && request.path === '/api/delegation/backend') {
          routingCalls.push(request)

          return { backend: 'model_map', ok: true }
        }

        if (routing && request.path === '/api/delegation/routing') {
          routingCalls.push(request)

          // A turned-off plugin registers no route backends: only Default can run.
          return {
            backends: [
              { available: true, builtin: true, description: '', label: 'default', name: 'default', reason: '' },
              ...(modelRoutes
                ? [
                    {
                      available: true,
                      builtin: false,
                      description: '',
                      label: 'Model routes',
                      name: 'model_map',
                      reason: ''
                    }
                  ]
                : [])
            ],
            blocked_reason: null,
            configured: 'default',
            model_map: { default: null, options: [] },
            profile_routes: { default: null, profiles: [] },
            profiles: ['default']
          }
        }

        if (request.path.startsWith('/api/model/options')) {
          return { providers: [] }
        }

        throw new Error('404: Not Found')
      }
    } as typeof window.hermesDesktop

    return routingCalls
  }

  const renderWithQuery = (ui: ReactNode) =>
    render(<QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>)

  it('gives an installed Advanced Delegation its own page: the Subagents routing editor, with the turn-on hint', async () => {
    const routingReads = mountDelegation()

    renderWithQuery(<Harness />)

    // Listed with no config_schema, under its product name, beside the schema page.
    await waitFor(() => expect(railItem('plugins:agent:advanced-delegation')?.textContent).toBe('Advanced Delegation'))
    expect(railItem('plugins:agent:notes')).toBeTruthy()

    fireEvent.click(railItem('plugins:agent:advanced-delegation')!)

    // The same editor Model › Subagents shows: mode picker + the plugin's turn-on hint.
    await screen.findByRole('radio', { name: /^Model routes/ })
    expect(screen.getByRole('radiogroup', { name: 'Routing' })).toBeTruthy()
    expect(screen.getByText('Advanced Delegation is installed but turned off for this profile.')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Turn on' })).toBeTruthy()
    // No dangling "Subagent defaults" heading: those fields stay on Model › Subagents, one link away.
    expect(screen.queryByRole('heading', { name: 'Subagent defaults' })).toBeNull()
    expect(screen.getByRole('link', { name: /Subagent defaults/ }).getAttribute('href')).toBe(
      '#/settings?tab=config:model&page=delegation'
    )
    // No schema form either.
    expect(screen.queryByRole('button', { name: 'Save settings' })).toBeNull()
    // Read for the profile the Settings selector edits (the active one here), like the schema pages.
    expect(routingReads.length).toBeGreaterThan(0)
    expect(routingReads.every(read => read.profile === 'default')).toBe(true)
  })

  it('reads and writes the Advanced Delegation page for the profile the Settings selector picked', async () => {
    const routingCalls = mountDelegation({ modelRoutes: true })

    $settingsScopeOverride.set('workbot')
    renderWithQuery(<Harness />)

    await waitFor(() => expect(railItem('plugins:agent:advanced-delegation')).toBeTruthy())
    fireEvent.click(railItem('plugins:agent:advanced-delegation')!)
    fireEvent.click(await screen.findByRole('radio', { name: /^Model routes/ }))

    // Reads and the mode write both target the selected profile.
    await waitFor(() => expect(routingCalls.some(call => call.method === 'PUT')).toBe(true))
    expect(routingCalls.every(call => call.profile === 'workbot')).toBe(true)
    // App Settings keeps its selected profile across pages, so the defaults link carries none.
    expect(screen.getByRole('link', { name: /Subagent defaults/ }).getAttribute('href')).toBe(
      '#/settings?tab=config:model&page=delegation'
    )
  })

  it('pins an embedded agent editor’s Advanced Delegation page to that agent', async () => {
    const routingCalls = mountDelegation({ modelRoutes: true })
    const owner = { profile: 'workbot' }

    // The app Settings selector points elsewhere: the pinned owner still wins.
    $settingsScopeOverride.set('other')
    renderWithQuery(
      <SettingsOwnerContext.Provider value={owner}>
        <AdvancedDelegationSettingsPage />
      </SettingsOwnerContext.Provider>
    )

    fireEvent.click(await screen.findByRole('radio', { name: /^Model routes/ }))
    await waitFor(() => expect(routingCalls.some(call => call.method === 'PUT')).toBe(true))
    expect(routingCalls.every(call => call.profile === 'workbot')).toBe(true)
    // The defaults link opens that agent's own Model › Subagents, not app Settings.
    expect(screen.getByRole('link', { name: /Subagent defaults/ }).getAttribute('href')).toBe(
      `#${agentSettingsSubpageHref(owner, 'model', 'delegation')}`
    )
  })

  it('says the Advanced Delegation page needs a newer Hermes when the routing endpoint is missing', async () => {
    mountDelegation({ routing: false })

    renderWithQuery(
      <>
        <AdvancedDelegationSettingsPage />
        <div data-testid="model-subagents">
          <DelegationRoutingSection scope="default" />
        </div>
      </>
    )

    expect(
      await screen.findByText('This Hermes is too old to edit subagent routing. Update Hermes to use this page.')
    ).toBeTruthy()
    expect(screen.queryByRole('radiogroup', { name: 'Routing' })).toBeNull()
    // Model › Subagents keeps its pre-routing shape: no notice, nothing at all.
    expect(screen.getByTestId('model-subagents').textContent).toBe('')
  })

  it('shows an overview with an empty state when no plugin has settings', async () => {
    requestGateway.mockImplementationOnce(async () => ({ plugins: [] }))
    render(<Harness />)

    await waitFor(() => expect(screen.getByText('No plugin has settings yet.')).toBeTruthy())
    expect(screen.getByRole('link', { name: /Manage plugins/ }).getAttribute('href')).toBe('#/capabilities?tab=plugins')
  })
})
