import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import type { HermesApiRequest } from '@/global'
import { setupTargetName } from '@/store/connection-names'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'

import { CustomEndpointsSettings } from './custom-endpoints-settings'
import { LocalModelsHardwareSection } from './local-models-hardware-section'
import { LocalModelsOwnerProvider } from './local-models-owner'
import { providerSettingsRoute } from './provider-settings-route'
import { ProvidersSettings } from './providers-settings'

import { SettingsView } from './index'

const active = vi.hoisted(() => ({ connectionId: 'local' }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<object>()),
  activeGatewayConnectionId: () => active.connectionId
}))

const requests: HermesApiRequest[] = []

const DEEPSEEK = {
  advanced: false,
  category: 'provider',
  description: '',
  is_password: true,
  is_set: false,
  provider: 'deepseek',
  provider_label: 'DeepSeek',
  redacted_value: null,
  tools: [],
  url: null
}

const answer = (path: string) =>
  path.startsWith('/api/env')
    ? { DEEPSEEK_API_KEY: DEEPSEEK }
    : path.startsWith('/api/providers/custom-endpoints')
      ? { endpoints: [] }
      : { providers: [] }

const moveWindowTo = (connectionId: string) =>
  act(async () => {
    active.connectionId = connectionId
    setApiRequestConnection(connectionId)
  })

const writes = () => requests.filter(request => request.method && request.method !== 'GET')

beforeEach(() => {
  requests.length = 0
  active.connectionId = 'local'
  window.hermesDesktop = {
    api: vi.fn(async (request: HermesApiRequest) => {
      requests.push(request)

      return answer(request.path)
    })
  } as never
  setApiRequestConnection('local')
  setApiRequestProfile('default')
  $activeGatewayProfile.set('default')
  $settingsScopeOverride.set(null)
  $profiles.set([])
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'studio', kind: 'remote', label: 'Studio' }
    ],
    primary: 'local'
  } as never)
})

afterEach(() => {
  cleanup()
  $connectionsRegistry.set(null)
})

describe('provider pages on two machines with an agent of the same name', () => {
  it('names the machine, and drops a typed key when the window moves to another one', async () => {
    render(
      <MemoryRouter>
        <ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />
      </MemoryRouter>
    )

    // The redesign lists only providers with a key; the rest open under "Add key".
    const field = async () => {
      const add = await screen.findByRole('button', { name: 'Add key' })

      if (add.getAttribute('aria-expanded') === 'false') {
        fireEvent.click(add)
      }

      return screen.findByPlaceholderText<HTMLInputElement>(/DeepSeek/)
    }

    fireEvent.change(await field(), { target: { value: 'typed-for-this-device' } })
    expect(screen.getByRole('status').textContent).toContain('This device')

    await moveWindowTo('studio')

    expect((await field()).value).toBe('')
    expect(screen.getByRole('status').textContent).toContain('Studio')
    expect(writes()).toEqual([])
  })

  it('starts a new endpoint over when the window moves to another machine', async () => {
    render(<CustomEndpointsSettings />)

    const url = () => screen.findByPlaceholderText<HTMLInputElement>('http://127.0.0.1:8081/v1')
    fireEvent.change(await url(), { target: { value: 'http://127.0.0.1:9/v1' } })

    await moveWindowTo('studio')

    expect((await url()).value).toBe('')
    await waitFor(() =>
      expect(requests.filter(request => request.path.includes('custom-endpoints')).at(-1)).toMatchObject({
        connectionId: 'studio',
        profile: 'default'
      })
    )
  })
})

describe('a classic link that names an agent and no machine', () => {
  it('reads and saves keys on the one machine it was opened on', async () => {
    $shellChoice.set(false)
    await moveWindowTo('studio')

    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={['/settings?tab=providers&pview=keys&agentProfile=default']}>
          <SettingsView onClose={vi.fn()} />
        </MemoryRouter>
      </QueryClientProvider>
    )

    fireEvent.change(await screen.findByPlaceholderText(/DeepSeek/), { target: { value: 'typed-for-studio' } })
    fireEvent.click(await screen.findByRole('button', { name: 'Save' }))
    await waitFor(() => expect(writes()).toHaveLength(1))

    const keys = requests.filter(request => request.path.startsWith('/api/env'))

    expect(new Set(keys.map(request => `${request.connectionId}/${request.profile}`))).toEqual(
      new Set(['studio/default'])
    )
    $shellChoice.set(null)
  })

  it('says on the endpoint form which machine it saves to', async () => {
    $shellChoice.set(false)
    await moveWindowTo('studio')

    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={['/settings?tab=providers&pview=custom-endpoints&agentProfile=default']}>
          <SettingsView onClose={vi.fn()} />
        </MemoryRouter>
      </QueryClientProvider>
    )

    await screen.findByPlaceholderText('http://127.0.0.1:8081/v1')
    expect(
      screen
        .getAllByRole('status')
        .map(note => note.textContent)
        .join()
    ).toContain('Studio')
    $shellChoice.set(null)
  })
})

describe('Local Models hardware', () => {
  it.each([
    ['studio', /Studio/],
    ['local', /^This (computer|machine)$/]
  ])('titles the hardware of %s with the machine it was measured on', (connectionId, title) => {
    render(
      <LocalModelsOwnerProvider value={{ connectionId, profile: 'default' }}>
        <LocalModelsHardwareSection hardware={undefined} />
      </LocalModelsOwnerProvider>
    )

    expect(screen.getByText(title)).toBeTruthy()
  })
})

describe('providerSettingsRoute', () => {
  it('opens app Settings for the window’s machine and pins any other one in the link', () => {
    expect(providerSettingsRoute({ connectionId: 'local', profile: 'research' })).toBe('/settings?tab=providers')
    expect($settingsScopeOverride.get()).toBe('research')

    $settingsScopeOverride.set(null)
    const params = new URLSearchParams(
      providerSettingsRoute({ connectionId: 'studio', profile: 'research' }, { key: 'DEEPSEEK_API_KEY', view: 'keys' })
    )

    expect(Object.fromEntries(params)).toMatchObject({
      agentProfile: 'research',
      connection: 'studio',
      key: 'DEEPSEEK_API_KEY',
      pview: 'keys'
    })
    expect($settingsScopeOverride.get()).toBeNull()
  })

  it('pins an explicit default agent, and nobody when the chat names none', () => {
    setApiRequestProfile('research')
    $activeGatewayProfile.set('research')

    const link = (profile: null | string) =>
      providerSettingsRoute({ connectionId: 'local', profile }, { view: 'local' })

    expect(link(null)).toBe('/settings?tab=providers&pview=local')
    expect($settingsScopeOverride.get()).toBeNull()
    expect(link('default')).toContain('agentProfile=default')
  })
})

describe('setupTargetName', () => {
  it('names an explicit default agent, and only the machine when no agent is named', () => {
    expect(setupTargetName('studio', 'default')).toBe('Hermes (Studio)')
    expect(setupTargetName('studio', null)).toBe('Studio')
  })
})
