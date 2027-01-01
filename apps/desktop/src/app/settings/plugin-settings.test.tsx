import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { createPluginContext } from '@/contrib/plugin'
import { type PluginSettingsRoute, resolvePluginSettingsTarget } from '@/contrib/settings-pages'
import { $agentPlugins, $agentPluginsStatus, type AgentPluginRow } from '@/store/agent-plugins'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { OverlayNav } from '../overlays/overlay-split-layout'

import { pluginSettingsNavChildren, PluginSettingsPane, usePluginSettingsEntries } from './plugin-settings'

const notesRow: AgentPluginRow = {
  description: 'Daily notes',
  key: 'notes',
  name: 'notes',
  settings_schema: [{ description: '', key: 'region', label: 'Region', required: false, type: 'string', value: 'us' }],
  source: 'user',
  status: 'enabled',
  version: '1.0.0'
}

const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>): Promise<unknown> => {
  if (method === 'plugins.manage' && params?.action === 'list') {
    return { plugins: [notesRow] }
  }

  if (method === 'plugins.manage' && params?.action === 'settings') {
    return { ok: true, plugin: notesRow }
  }

  return {}
})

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
    // The chat in front and Settings are on the same agent of this computer.
    setApiRequestConnection('local')
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
  })

  afterEach(() => {
    cleanup()
    disposers.splice(0).forEach(dispose => dispose())
    setApiRequestConnection(null)
    $connection.set(null)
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
    // Disabled until an edit.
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

  it('shows an overview with an empty state when no plugin has settings', async () => {
    requestGateway.mockImplementationOnce(async () => ({ plugins: [] }))
    render(<Harness />)

    await waitFor(() => expect(screen.getByText('No plugin has settings yet.')).toBeTruthy())
    expect(screen.getByRole('link', { name: /Manage plugins/ }).getAttribute('href')).toBe('#/capabilities?tab=plugins')
  })

  it('offers a sub-page switcher in the redesign, where no rail lists the children', async () => {
    const previousChoice = $shellChoice.get()
    $shellChoice.set(true)

    try {
      const ctx = createPluginContext('notes', dispose => disposers.push(dispose))

      ctx.registerSettingsPage({
        children: [{ id: 'history', render: () => <p>History content</p>, title: 'History' }],
        id: 'main',
        render: () => <p>Notes home</p>,
        title: 'Notes'
      })

      render(<Harness />)

      await waitFor(() => expect(railItem('plugins:desktop:notes:main')).toBeTruthy())
      fireEvent.click(railItem('plugins:desktop:notes:main')!)

      expect(screen.getByText('Notes home')).toBeTruthy()

      const tab = (name: string) => within(screen.getByRole('tablist', { name: 'Notes' })).getByRole('tab', { name })

      // The landing page is the first segment; the folded config_schema form
      // (this row's own plugin) joins its child sub-page.
      expect(tab('Notes').getAttribute('aria-selected')).toBe('true')
      expect(tab('History').getAttribute('aria-selected')).toBe('false')
      expect(tab('Agent settings').getAttribute('aria-selected')).toBe('false')

      fireEvent.click(tab('History'))
      expect(screen.getByText('History content')).toBeTruthy()
      expect(tab('History').getAttribute('aria-selected')).toBe('true')

      fireEvent.click(tab('Agent settings'))
      await waitFor(() => expect(screen.getByLabelText(/Region/)).toBeTruthy())
      expect(tab('Agent settings').getAttribute('aria-selected')).toBe('true')

      fireEvent.click(tab('Notes'))
      expect(screen.getByText('Notes home')).toBeTruthy()
    } finally {
      $shellChoice.set(previousChoice)
    }
  })

  it.each([
    ['redesign', true],
    ['classic', false]
  ])('hides the generated form for a page that replaces it, until that page crashes (%s)', async (_name, portal) => {
    const previousChoice = $shellChoice.get()
    const quiet = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    $shellChoice.set(portal)

    try {
      const ctx = createPluginContext('notes', dispose => disposers.push(dispose))
      const page = { hideAgentSettings: true, id: 'main', title: 'Notes' }
      const remove = ctx.registerSettingsPage({ ...page, render: () => <p>Notes home</p> })

      render(<Harness />)
      await waitFor(() => expect($agentPlugins.get()).toHaveLength(1))
      fireEvent.click(railItem('plugins:desktop:notes:main')!)

      expect(screen.getByText('Notes home')).toBeTruthy()
      expect(screen.queryByText('Agent settings')).toBeNull()
      expect(railItem('plugins:agent:notes')).toBeNull()
      expect(screen.queryByLabelText(/Region/)).toBeNull()

      act(() => {
        remove()
        ctx.registerSettingsPage({
          ...page,
          render: () => {
            throw new Error('page broke')
          }
        })
      })

      expect(screen.getByText('page broke')).toBeTruthy()
      fireEvent.change(screen.getByLabelText(/Region/), { target: { value: 'eu' } })
      fireEvent.click(screen.getByRole('button', { name: 'Save settings' }))
      await waitFor(() =>
        expect(requestGateway).toHaveBeenCalledWith(
          'plugins.manage',
          expect.objectContaining({ action: 'settings', key: 'notes', values: { region: 'eu' } })
        )
      )
    } finally {
      quiet.mockRestore()
      $shellChoice.set(previousChoice)
    }
  })

  it('keeps sub-pages on the classic rail without drawing the switcher', async () => {
    const previousChoice = $shellChoice.get()
    $shellChoice.set(false)

    try {
      const ctx = createPluginContext('weather', dispose => disposers.push(dispose))

      ctx.registerSettingsPage({
        children: [{ id: 'units', render: () => <p>Units content</p>, title: 'Units' }],
        id: 'main',
        render: () => <p>Weather home</p>,
        title: 'Weather'
      })

      render(<Harness />)
      fireEvent.click(railItem('plugins:desktop:weather:main')!)
      expect(screen.getByText('Weather home')).toBeTruthy()
      expect(screen.queryByRole('tablist')).toBeNull()

      const scroller = () => screen.getByText(/Weather home|Units content/).closest('.overflow-y-auto')!
      scroller().scrollTop = 500
      fireEvent.click(screen.getByRole('button', { name: 'Units' }))
      expect(screen.getByText('Units content')).toBeTruthy()
      expect(scroller().scrollTop).toBe(0)
    } finally {
      $shellChoice.set(previousChoice)
    }
  })
})
