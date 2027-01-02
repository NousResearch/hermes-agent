import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import { I18nProvider, resolveTranslations, useI18n } from '@/i18n'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'
import { deferred } from '@/test/deferred'

import { ModelSettings } from './model-settings'
import { SettingsOwnerContext } from './profile-scope'

// Radix Select calls scrollIntoView on its items when the content opens; jsdom
// doesn't implement it (nor hasPointerCapture / releasePointerCapture), so stub
// them to let the dropdown open in tests.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const getGlobalModelInfo = vi.fn()
const getGlobalModelOptions = vi.fn()
// The MoA verdict's own request (it also lists providers that are not connected), kept apart so
// the page's catalog sequences below are not consumed by it.
const getUnconfiguredModelOptions = vi.fn()
const getAuxiliaryModels = vi.fn()
const getMoaModels = vi.fn()
const setModelAssignment = vi.fn()
const getRecommendedDefaultModel = vi.fn()
const saveMoaModels = vi.fn()
const setEnvVar = vi.fn()
const getHermesConfigRecord = vi.fn()
const saveHermesConfig = vi.fn()
const startManualLocalEndpoint = vi.fn()
const startManualOnboarding = vi.fn()
const startManualProviderOAuth = vi.fn()
let profileSwitchHandler: (() => void) | null = null

// Keep the real read-origin helpers (WeakMap peek/bind) live: the shared
// config hook reaches them through the barrel, and a bare mock would throw.
vi.mock('@/hermes', async () => ({
  ...(await vi.importActual<typeof ConfigApi>('@/api/config')),
  getGlobalModelInfo: (profile?: null | string) => getGlobalModelInfo(profile),
  getGlobalModelOptions: (opts?: { includeUnconfigured?: boolean }, profile?: null | string) =>
    opts?.includeUnconfigured ? getUnconfiguredModelOptions(opts, profile) : getGlobalModelOptions(opts, profile),
  getAuxiliaryModels: (profile?: null | string) => getAuxiliaryModels(profile),
  getApiRequestProfile: () => 'default',
  getMoaModels: (profile?: null | string) => getMoaModels(profile),
  profileScopeKey: (scope?: null | string | { connectionId?: string; profile: string }) =>
    scope && typeof scope === 'object' ? `${scope.connectionId}::${scope.profile}` : (scope ?? '').trim() || 'default',
  setModelAssignment: (body: unknown) => setModelAssignment(body),
  getRecommendedDefaultModel: (slug: string) => getRecommendedDefaultModel(slug),
  saveMoaModels: (body: unknown) => saveMoaModels(body),
  setEnvVar: (key: string, value: string) => setEnvVar(key, value),
  getHermesConfigRecord: () => getHermesConfigRecord(),
  saveHermesConfig: (config: unknown) => saveHermesConfig(config),
  setApiRequestProfile: () => {}
}))

vi.mock('@/store/onboarding', () => ({
  startManualLocalEndpoint: (...args: unknown[]) => startManualLocalEndpoint(...args),
  startManualOnboarding: (...args: unknown[]) => startManualOnboarding(...args),
  startManualProviderOAuth: (...args: unknown[]) => startManualProviderOAuth(...args)
}))

vi.mock('../hooks/use-on-profile-switch', () => ({
  useOnProfileSwitch: (handler: () => void) => {
    profileSwitchHandler = handler
  }
}))

beforeEach(() => {
  getGlobalModelInfo.mockResolvedValue({ provider: 'nous', model: 'hermes-4' })
  getGlobalModelOptions.mockResolvedValue({
    providers: [
      {
        name: 'Nous',
        slug: 'nous',
        models: ['hermes-4', 'hermes-4-mini'],
        authenticated: true,
        capabilities: { 'hermes-4': { reasoning: true, fast: true } }
      }
    ]
  })
  getUnconfiguredModelOptions.mockResolvedValue({ providers: [] })
  getAuxiliaryModels.mockResolvedValue({
    main: { provider: 'nous', model: 'hermes-4' },
    tasks: [{ task: 'vision', provider: 'auto', model: '', base_url: '' }]
  })
  getMoaModels.mockResolvedValue(null)
  setModelAssignment.mockResolvedValue({ ok: true, provider: 'nous', model: 'hermes-4', gateway_tools: [] })
  getRecommendedDefaultModel.mockResolvedValue({ provider: 'nous', model: 'hermes-4', free_tier: null })
  setEnvVar.mockResolvedValue({ ok: true })
  getHermesConfigRecord.mockResolvedValue({ agent: { reasoning_effort: 'medium', service_tier: 'normal' } })
  saveHermesConfig.mockResolvedValue({ ok: true })
})

afterEach(() => {
  cleanup()
  // A success toast arms a 5 s auto-dismiss timer; left running, it fires after this file's
  // jsdom window is gone and vitest reports "window is not defined" as an unhandled error.
  clearNotifications()
  vi.clearAllMocks()
  profileSwitchHandler = null
})

function renderModelSettings(scopeProfile?: string, agentLayout = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(<ModelSettings agentLayout={agentLayout} scopeProfile={scopeProfile} />, {
    // Keep the real router/query context when a pinned page is rerendered for another profile.
    // The aux-task deep-link highlight reads useSearchParams, so the page needs a router here.
    wrapper: ({ children }) => (
      <MemoryRouter>
        <QueryClientProvider client={client}>{children}</QueryClientProvider>
      </MemoryRouter>
    )
  })
}

describe('ModelSettings profile scope', () => {
  // #90549: the API helpers treat `null` as "deliberately target the
  // primary/default profile". A page following the active profile must pass
  // `undefined`, or every read repaints the primary's model and the user's
  // change looks reverted.
  it('follows the active profile (undefined, never null) when unscoped', async () => {
    renderModelSettings()

    await waitFor(() => expect(getGlobalModelInfo).toHaveBeenCalledWith(undefined))
    expect(getGlobalModelOptions).toHaveBeenCalledWith(undefined, undefined)
    expect(getAuxiliaryModels).toHaveBeenCalledWith(undefined)
    expect(getMoaModels).toHaveBeenCalledWith(undefined)
  })

  it('reads through the explicit scope override when one is set', async () => {
    renderModelSettings('research')

    await waitFor(() => expect(getGlobalModelInfo).toHaveBeenCalledWith('research'))
    expect(getGlobalModelOptions).toHaveBeenCalledWith(undefined, 'research')
    expect(getAuxiliaryModels).toHaveBeenCalledWith('research')
    expect(getMoaModels).toHaveBeenCalledWith('research')
  })
})

describe('ModelSettings auxiliary deep links', () => {
  it.each([true, false])(
    'reveals and focuses Vision before consuming its link (agent layout: %s)',
    async agentLayout => {
      const auxiliary = Promise.withResolvers<{
        main: { provider: string; model: string }
        tasks: { task: string; provider: string; model: string; base_url: string }[]
      }>()

      getAuxiliaryModels.mockReturnValueOnce(auxiliary.promise)
      const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

      function Location() {
        return <output data-testid="route">{useLocation().search}</output>
      }

      render(
        <MemoryRouter initialEntries={['/settings?tab=config:model&aux=vision&panel=settings']}>
          <QueryClientProvider client={client}>
            <ModelSettings advancedOpen={false} agentLayout={agentLayout} />
            <Location />
          </QueryClientProvider>
        </MemoryRouter>
      )

      expect(screen.getByTestId('route').textContent).toContain('aux=vision')
      expect(window.document.getElementById('aux-task-vision')).toBeNull()

      await act(async () => {
        auxiliary.resolve({
          main: { provider: 'nous', model: 'hermes-4' },
          tasks: [{ task: 'vision', provider: 'auto', model: '', base_url: '' }]
        })
      })

      await waitFor(() => expect(screen.getByTestId('route').textContent).not.toContain('aux='))
      const vision = window.document.getElementById('aux-task-vision')

      expect(vision).not.toBeNull()
      expect(window.document.activeElement).toBe(vision)
      expect(vision?.closest('details')?.open).toBe(agentLayout ? true : undefined)
      expect(screen.getByTestId('route').textContent).toContain('panel=settings')
      expect(setModelAssignment).not.toHaveBeenCalled()
      client.clear()
    }
  )
})

describe('ModelSettings', () => {
  it('keeps the everyday main-model tuning on the agent page and only routes folded', async () => {
    $shellChoice.set(true)
    try {
      renderModelSettings(undefined, true)

      const reasoning = await screen.findByRole('combobox', { name: 'Reasoning' })
      expect(reasoning.closest('details')).toBeNull()
      expect(screen.getByRole('switch', { name: 'Fast' }).closest('details')).toBeNull()
      // Auxiliary routes remain the advanced plumbing under Advanced.
      const advanced = screen.getByText('Advanced').closest('details')!
      expect(advanced.contains(reasoning)).toBe(false)
      expect(within(advanced).getByText('Vision')).toBeTruthy()
    } finally {
      $shellChoice.set(null)
    }
  })

  it('labels the main provider, model and default controls independently', async () => {
    renderModelSettings()

    expect(await screen.findByRole('combobox', { name: 'Provider' })).toBeTruthy()
    expect(screen.getByRole('combobox', { name: 'Model' })).toBeTruthy()
    expect(await screen.findByRole('combobox', { name: 'Reasoning' })).toBeTruthy()
    expect(screen.getByText('Provider', { exact: true })).toBeTruthy()
    expect(screen.getByText('Model', { exact: true })).toBeTruthy()
    expect(setModelAssignment).not.toHaveBeenCalled()
  })
  it.each(['custom', 'local', 'custom:lab'])(
    'opens local endpoint setup when %s has no inventory row',
    async provider => {
      getGlobalModelInfo.mockResolvedValueOnce({ provider, model: '' })
      getGlobalModelOptions.mockResolvedValueOnce({ providers: [] })

      renderModelSettings('leverage-ai')

      const providerSelect = (await screen.findAllByRole('combobox'))[0]

      expect(providerSelect.textContent).toContain(provider)
      expect(screen.queryByText(/undefined/)).toBeNull()
      expect(screen.queryByText(/signs in through your browser/)).toBeNull()

      fireEvent.click(await screen.findByRole('button', { name: 'Set up provider' }))

      expect(startManualLocalEndpoint).toHaveBeenCalledOnce()
      expect(startManualLocalEndpoint).toHaveBeenCalledWith(null, 'leverage-ai')
      expect(startManualOnboarding).not.toHaveBeenCalled()
      expect(startManualProviderOAuth).not.toHaveBeenCalled()
    }
  )

  it('opens the generic provider picker for an unknown provider with no inventory row', async () => {
    getGlobalModelInfo.mockResolvedValueOnce({ provider: 'retired-provider', model: '' })
    getGlobalModelOptions.mockResolvedValueOnce({ providers: [] })

    renderModelSettings('leverage-ai')

    fireEvent.click(await screen.findByRole('button', { name: 'Set up provider' }))

    expect(startManualOnboarding).toHaveBeenCalledOnce()
    expect(startManualOnboarding).toHaveBeenCalledWith(undefined, 'leverage-ai')
    expect(startManualLocalEndpoint).not.toHaveBeenCalled()
    expect(startManualProviderOAuth).not.toHaveBeenCalled()
  })

  it('deep-links a known OAuth provider row into its scoped setup flow', async () => {
    getGlobalModelInfo.mockResolvedValueOnce({ provider: 'anthropic', model: '' })
    getGlobalModelOptions.mockResolvedValueOnce({
      providers: [
        {
          name: 'Anthropic',
          slug: 'anthropic',
          models: [],
          authenticated: false,
          auth_type: 'oauth'
        }
      ]
    })

    renderModelSettings('leverage-ai')

    fireEvent.click(await screen.findByRole('button', { name: 'Set up Anthropic' }))

    expect(startManualProviderOAuth).toHaveBeenCalledWith('anthropic', 'leverage-ai')
    expect(startManualLocalEndpoint).not.toHaveBeenCalled()
    expect(startManualOnboarding).not.toHaveBeenCalled()
  })

  it('replaces the selected provider and model when the active profile changes', async () => {
    getGlobalModelInfo
      .mockResolvedValueOnce({ provider: 'custom', model: 'local-a' })
      .mockResolvedValueOnce({ provider: 'nous', model: 'hermes-4' })
    getGlobalModelOptions
      .mockResolvedValueOnce({
        providers: [
          {
            name: 'Custom A',
            slug: 'custom',
            models: ['local-a'],
            authenticated: true
          }
        ]
      })
      .mockResolvedValueOnce({
        providers: [
          {
            name: 'Nous',
            slug: 'nous',
            models: ['hermes-4'],
            authenticated: true,
            capabilities: { 'hermes-4': { reasoning: true, fast: true } }
          }
        ]
      })

    renderModelSettings()
    expect((await screen.findAllByRole('combobox'))[0].textContent).toContain('Custom A')

    await act(async () => {
      profileSwitchHandler?.()
    })

    await waitFor(() => expect(getGlobalModelInfo).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.getAllByRole('combobox')[0].textContent).toContain('Nous'))
    expect(screen.queryByRole('button', { name: 'Set up provider' })).toBeNull()
  })

  it('preserves a user-defined provider endpoint when applying the main model', async () => {
    getGlobalModelOptions.mockResolvedValueOnce({
      providers: [
        {
          name: 'Nous',
          slug: 'nous',
          models: ['hermes-4'],
          authenticated: true
        },
        {
          name: 'Ollama',
          slug: 'local-ollama',
          models: ['qwen3:latest'],
          authenticated: true,
          is_user_defined: true,
          api_url: 'http://localhost:11434/v1'
        }
      ]
    })
    setModelAssignment.mockResolvedValueOnce({
      ok: true,
      provider: 'local-ollama',
      model: 'qwen3:latest',
      gateway_tools: []
    })

    renderModelSettings()

    const providerSelect = (await screen.findAllByRole('combobox'))[0]
    fireEvent.click(providerSelect)
    fireEvent.click(await screen.findByRole('option', { name: 'Ollama' }))

    const modelSelect = (await screen.findAllByRole('combobox'))[1]
    fireEvent.click(modelSelect)
    fireEvent.click(await screen.findByRole('option', { name: 'qwen3:latest' }))

    fireEvent.click(await screen.findByRole('button', { name: 'Apply' }))

    await waitFor(() =>
      expect(setModelAssignment).toHaveBeenCalledWith({
        model: 'qwen3:latest',
        provider: 'local-ollama',
        scope: 'main',
        base_url: 'http://localhost:11434/v1'
      })
    )
  })

  it('matches a saved custom:<key> main provider to its catalog row', async () => {
    // model.info reports a user-defined provider as `custom:<key>`, while the
    // catalog row carries the bare key as its slug plus the alias list.
    getGlobalModelInfo.mockResolvedValueOnce({ provider: 'custom:lab', model: 'lab-large' })
    getGlobalModelOptions.mockResolvedValueOnce({
      providers: [
        {
          name: 'Lab',
          slug: 'lab',
          aliases: ['custom:lab', 'lab'],
          models: ['lab-small', 'lab-large'],
          authenticated: true,
          is_user_defined: true,
          api_url: 'http://lab.local/v1'
        }
      ]
    })

    renderModelSettings()

    await waitFor(() => expect(screen.getAllByRole('combobox')[0].textContent).toBe('Lab'))
    expect(screen.queryByRole('button', { name: 'Set up provider' })).toBeNull()

    fireEvent.click(await screen.findByRole('button', { name: 'Apply' }))

    await waitFor(() =>
      expect(setModelAssignment).toHaveBeenCalledWith({
        model: 'lab-large',
        provider: 'custom:lab',
        scope: 'main',
        base_url: 'http://lab.local/v1'
      })
    )
  })

  it('writes the profile default speed (service_tier) as a sparse patch, never the cached snapshot', async () => {
    // The cached record is a default-expanded snapshot; a CLI pin made after it
    // loaded is not in it. Echoing the whole record back would reset that
    // auxiliary slot to auto/'' (#95460) — only the edited key may be sent.
    getHermesConfigRecord.mockResolvedValue({
      agent: { reasoning_effort: 'medium', service_tier: 'normal' },
      auxiliary: { curator: { provider: 'auto', model: '', reasoning_effort: 'high' } }
    })
    renderModelSettings()
    await waitFor(() => expect(getHermesConfigRecord).toHaveBeenCalled())

    const fastSwitch = await screen.findByRole('switch')
    fireEvent.click(fastSwitch)

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledWith({ agent: { service_tier: 'fast' } }))
  })

  it('hides the reasoning/speed defaults when the main model reports no capabilities', async () => {
    getGlobalModelOptions.mockResolvedValueOnce({
      providers: [
        {
          name: 'Nous',
          slug: 'nous',
          models: ['hermes-4'],
          authenticated: true,
          capabilities: { 'hermes-4': { reasoning: false, fast: false } }
        }
      ]
    })

    renderModelSettings()
    await waitFor(() => expect(getHermesConfigRecord).toHaveBeenCalled())

    expect(screen.queryByRole('switch')).toBeNull()
  })

  it('renders plugin-registered auxiliary tasks after the built-ins with the server label (#40880)', async () => {
    getAuxiliaryModels.mockResolvedValueOnce({
      main: { provider: 'nous', model: 'hermes-4' },
      tasks: [
        { task: 'vision', provider: 'auto', model: '', base_url: '' },
        {
          task: 'grill_tab',
          provider: 'openrouter',
          model: 'openai/gpt-5-mini',
          base_url: '',
          label: 'Grill Tab',
          hint: 'Tab-to-grill questions and brief synthesis',
          plugin: 'grill-tab'
        }
      ]
    })
    await renderModelSettings()

    const pluginRow = await screen.findByText('Grill Tab')
    expect(pluginRow).toBeTruthy()
    expect(screen.getByText('Tab-to-grill questions and brief synthesis')).toBeTruthy()
    // Server-declared label is used for the plugin row only; built-ins keep i18n labels.
    expect(screen.getByText('Vision')).toBeTruthy()
    // Built-ins render first; the plugin row is appended.
    const vision = document.getElementById('aux-task-vision')
    const grill = document.getElementById('aux-task-grill_tab')
    expect(vision && grill && vision.compareDocumentPosition(grill) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('shows an unpinned inheriting plugin task as following its base, and offers Follow once pinned', async () => {
    getAuxiliaryModels.mockResolvedValueOnce({
      main: { provider: 'nous', model: 'hermes-4' },
      tasks: [
        { task: 'compression', provider: 'openrouter', model: 'vendor/fast', base_url: '' },
        {
          task: 'side_task',
          provider: 'auto',
          model: '',
          base_url: '',
          label: 'Side model',
          hint: 'side model for side',
          plugin: 'side',
          inherit_from: 'compression',
          effective: { provider: 'openrouter', model: 'vendor/fast', base_url: '' }
        },
        {
          task: 'pinned_task',
          provider: 'nous',
          model: 'hermes-4',
          base_url: '',
          label: 'Pinned side',
          hint: 'pinned',
          plugin: 'side',
          inherit_from: 'compression',
          effective: { provider: 'nous', model: 'hermes-4', base_url: '' }
        }
      ]
    })
    await renderModelSettings()

    expect(await screen.findByText('inherits Compression · openrouter · vendor/fast')).toBeTruthy()
    // Only the pinned inheriting row offers the way back to its base.
    const follow = screen.getAllByRole('button', { name: 'Follow Compression' })
    expect(follow).toHaveLength(1)
    expect(document.getElementById('aux-task-pinned_task')?.contains(follow[0])).toBe(true)

    fireEvent.click(follow[0])
    await waitFor(() =>
      expect(setModelAssignment).toHaveBeenCalledWith({
        model: '',
        provider: 'auto',
        reasoning_effort: null,
        scope: 'auxiliary',
        task: 'pinned_task'
      })
    )
  })

  it('edits auxiliary reasoning effort and applies it with the assignment', async () => {
    getAuxiliaryModels.mockResolvedValueOnce({
      main: { provider: 'nous', model: 'hermes-4' },
      tasks: [{ task: 'vision', provider: 'nous', model: 'hermes-4', base_url: '', reasoning_effort: null }]
    })

    renderModelSettings()

    expect(screen.queryByRole('combobox', { name: 'Vision reasoning effort' })).toBeNull()

    fireEvent.click((await screen.findAllByRole('button', { name: 'Change' }))[0])

    fireEvent.click(await screen.findByRole('combobox', { name: 'Vision reasoning effort' }))
    fireEvent.click(await screen.findByRole('option', { name: 'High' }))

    const applyButtons = await screen.findAllByRole('button', { name: 'Apply' })
    fireEvent.click(applyButtons.at(-1)!)

    await waitFor(() =>
      expect(setModelAssignment).toHaveBeenCalledWith({
        model: 'hermes-4',
        provider: 'nous',
        scope: 'auxiliary',
        task: 'vision',
        reasoning_effort: 'high'
      })
    )
  })

  it('refreshes the provider catalog before choosing an auxiliary model', async () => {
    getGlobalModelOptions
      .mockResolvedValueOnce({
        providers: [
          {
            name: 'Local Gateway',
            slug: 'custom:work',
            models: ['cached-model'],
            authenticated: true,
            is_user_defined: true
          }
        ]
      })
      .mockResolvedValueOnce({
        providers: [
          {
            name: 'Local Gateway',
            slug: 'custom:work',
            models: ['cached-model', 'live-model'],
            authenticated: true,
            is_user_defined: true
          }
        ]
      })
    getAuxiliaryModels.mockResolvedValueOnce({
      main: { provider: 'nous', model: 'hermes-4' },
      tasks: [{ task: 'vision', provider: 'custom:work', model: 'cached-model', base_url: '' }]
    })

    await renderModelSettings()

    fireEvent.click(
      await screen.findByRole('button', { name: resolveTranslations('en').shell.modelMenu.refreshModels })
    )

    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalledWith({ refresh: true }, undefined))

    fireEvent.click((await screen.findAllByRole('button', { name: 'Change' }))[0])

    const auxiliaryModelSelect = screen.getByRole('combobox', { name: 'Vision model' })
    expect(auxiliaryModelSelect).toBeTruthy()
    fireEvent.click(auxiliaryModelSelect!)

    expect(await screen.findByRole('option', { name: 'live-model' })).toBeTruthy()
  })

  it.each([
    ['active', 'success'],
    ['active', 'failure'],
    ['pinned', 'success'],
    ['pinned', 'failure']
  ] as const)(
    'keeps the new profile catalog after the %s profile switch and a late %s from its old auxiliary refresh',
    async (mode, outcome) => {
      const staleCatalog = {
        providers: [{ name: 'Old A', slug: 'old-a', models: ['old-a-model'], authenticated: true }]
      }

      const freshCatalog = {
        providers: [{ name: 'Profile B', slug: 'nous', models: ['model-b'], authenticated: true }]
      }

      const pendingA = deferred<typeof staleCatalog>()
      const pendingB = deferred<typeof freshCatalog>()
      getGlobalModelOptions
        .mockResolvedValueOnce({
          providers: [{ name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true }]
        })
        .mockReturnValueOnce(pendingA.promise)
        .mockResolvedValueOnce(freshCatalog)
        .mockReturnValueOnce(pendingB.promise)
      getGlobalModelInfo
        .mockResolvedValueOnce({ provider: 'nous', model: 'hermes-4' })
        .mockResolvedValueOnce({ provider: 'nous', model: 'model-b' })

      const view = renderModelSettings(mode === 'pinned' ? 'alpha' : undefined)
      const refreshButton = await screen.findByRole('button', {
        name: resolveTranslations('en').shell.modelMenu.refreshModels
      })
      await waitFor(() => expect(refreshButton).toHaveProperty('disabled', false))
      fireEvent.click(refreshButton)
      expect(getGlobalModelOptions).toHaveBeenLastCalledWith({ refresh: true }, mode === 'pinned' ? 'alpha' : undefined)
      expect(refreshButton).toHaveProperty('disabled', true)

      if (mode === 'pinned') {
        view.rerender(<ModelSettings scopeProfile="beta" />)
      } else {
        await act(async () => profileSwitchHandler?.())
      }

      await waitFor(() => expect(screen.getAllByRole('combobox')[0].textContent).toContain('Profile B'))
      await waitFor(() => expect(refreshButton).toHaveProperty('disabled', false))
      fireEvent.click(refreshButton)
      expect(getGlobalModelOptions).toHaveBeenLastCalledWith({ refresh: true }, mode === 'pinned' ? 'beta' : undefined)

      await act(async () => {
        if (outcome === 'success') {
          pendingA.resolve(staleCatalog)
        } else {
          pendingA.reject(new Error('Old profile failed'))
        }
      })
      expect(screen.queryByText('Old profile failed')).toBeNull()
      expect(screen.getAllByRole('combobox')[0].textContent).toContain('Profile B')
      // A's finally must not clear B's in-flight indicator or re-enable another refresh.
      expect(refreshButton).toHaveProperty('disabled', true)
      fireEvent.click(screen.getAllByRole('combobox')[0])
      expect(screen.queryByRole('option', { name: 'Old A' })).toBeNull()
      expect(screen.getByRole('option', { name: 'Profile B' })).toBeTruthy()
      fireEvent.keyDown(screen.getByRole('listbox'), { key: 'Escape' })

      await act(async () => pendingB.resolve(freshCatalog))
      await waitFor(() => expect(refreshButton).toHaveProperty('disabled', false))
    }
  )

  it('keeps the catalog usable when an auxiliary refresh fails and allows a retry', async () => {
    getGlobalModelOptions
      .mockResolvedValueOnce({
        providers: [{ name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true }]
      })
      .mockRejectedValueOnce(new Error('Catalog unavailable'))
      .mockResolvedValueOnce({
        providers: [{ name: 'Nous', slug: 'nous', models: ['hermes-4', 'new-model'], authenticated: true }]
      })
    renderModelSettings('research')
    const refreshButton = await screen.findByRole('button', {
      name: resolveTranslations('en').shell.modelMenu.refreshModels
    })
    await waitFor(() => expect(refreshButton).toHaveProperty('disabled', false))
    fireEvent.click(refreshButton)
    await screen.findByText('Catalog unavailable')
    expect(screen.getAllByRole('combobox')[0].textContent).toContain('Nous')
    expect(refreshButton).toHaveProperty('disabled', false)
    fireEvent.click(refreshButton)
    await waitFor(() => expect(screen.queryByText('Catalog unavailable')).toBeNull())
    expect(getGlobalModelOptions).toHaveBeenLastCalledWith({ refresh: true }, 'research')
  })

  it('keeps newly found models when Set to main reloads the page during a refresh', async () => {
    const catalog = (...models: string[]) => ({
      providers: [
        { name: 'Local Gateway', slug: 'custom:work', models, authenticated: true, is_user_defined: true },
        { name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true }
      ]
    })

    const live = deferred<ReturnType<typeof catalog>>()
    const reload = deferred<ReturnType<typeof catalog>>()
    getGlobalModelOptions
      .mockResolvedValueOnce(catalog('cached-model'))
      .mockReturnValueOnce(live.promise)
      .mockReturnValueOnce(reload.promise)
    getAuxiliaryModels.mockResolvedValue({
      main: { provider: 'nous', model: 'hermes-4' },
      tasks: [{ task: 'vision', provider: 'custom:work', model: 'cached-model', base_url: '' }]
    })

    renderModelSettings()
    fireEvent.click(
      await screen.findByRole('button', { name: resolveTranslations('en').shell.modelMenu.refreshModels })
    )
    fireEvent.click(screen.getAllByRole('button', { name: 'Set to main' })[1])
    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalledTimes(3))
    await act(async () => live.resolve(catalog('cached-model', 'live-model')))
    await act(async () => reload.resolve(catalog('cached-model')))

    const change = screen.getAllByRole('button', { name: 'Change' })[0]
    await waitFor(() => expect(change).toHaveProperty('disabled', false))
    fireEvent.click(change)
    fireEvent.click(screen.getByRole('combobox', { name: 'Vision model' }))
    expect(await screen.findByRole('option', { name: 'live-model' })).toBeTruthy()
  })

  it('leaves an unrelated load error in place while refreshing models', async () => {
    getAuxiliaryModels.mockRejectedValueOnce(new Error('Auxiliary settings unavailable'))
    getGlobalModelOptions
      .mockResolvedValueOnce({ providers: [{ name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true }] })
      .mockRejectedValueOnce(new Error('Catalog unavailable'))
    renderModelSettings()

    const refresh = await screen.findByRole('button', { name: resolveTranslations('en').shell.modelMenu.refreshModels })
    await screen.findByText('Auxiliary settings unavailable')
    fireEvent.click(refresh)
    await screen.findByText('Catalog unavailable')
    expect(screen.getByText('Auxiliary settings unavailable')).toBeTruthy()

    fireEvent.click(refresh)
    await waitFor(() => expect(screen.queryByText('Catalog unavailable')).toBeNull())
    expect(screen.getByText('Auxiliary settings unavailable')).toBeTruthy()
  })

  it('assigns an auxiliary task to the main model via setModelAssignment', async () => {
    renderModelSettings()

    // One "Set to main" button per task slot; the first is Vision.
    const setToMainButtons = await screen.findAllByRole('button', { name: 'Set to main' })
    fireEvent.click(setToMainButtons[0])

    await waitFor(() =>
      expect(setModelAssignment).toHaveBeenCalledWith({
        model: 'hermes-4',
        provider: 'nous',
        scope: 'auxiliary',
        task: 'vision'
      })
    )
  })

  it('keeps config-backed settings usable when live model metadata times out (#63214)', async () => {
    getGlobalModelInfo.mockRejectedValueOnce(new Error('Model metadata request timed out'))

    renderModelSettings()

    // Auxiliary assignments are a config-file read: they must still render
    // instead of the whole page waiting on the hung metadata probe.
    expect((await screen.findAllByRole('button', { name: 'Set to main' })).length).toBeGreaterThan(0)
    // The failure surfaces in the load banner rather than skeletons forever.
    await waitFor(() => expect(screen.getByText('Model metadata request timed out')).toBeTruthy())
    // The main-model selector still resolves from the config-backed auxiliary
    // read, so the page is interactive, not just an error shell.
    await waitFor(() => expect(screen.getAllByRole('combobox')[0].textContent).toContain('Nous'))
  })

  it('carries the user-defined endpoint when an aux slot is set to a local main model', async () => {
    getGlobalModelOptions.mockResolvedValueOnce({
      providers: [
        {
          name: 'Ollama',
          slug: 'local-ollama',
          models: ['qwen3:latest'],
          authenticated: true,
          is_user_defined: true,
          api_url: 'http://localhost:11434/v1'
        }
      ]
    })
    getGlobalModelInfo.mockResolvedValueOnce({ provider: 'local-ollama', model: 'qwen3:latest' })
    getAuxiliaryModels.mockResolvedValueOnce({
      main: { provider: 'local-ollama', model: 'qwen3:latest' },
      tasks: [{ task: 'vision', provider: 'auto', model: '', base_url: '' }]
    })

    renderModelSettings()

    const setToMainButtons = await screen.findAllByRole('button', { name: 'Set to main' })
    fireEvent.click(setToMainButtons[0])

    await waitFor(() =>
      expect(setModelAssignment).toHaveBeenCalledWith({
        model: 'qwen3:latest',
        provider: 'local-ollama',
        scope: 'auxiliary',
        task: 'vision',
        base_url: 'http://localhost:11434/v1'
      })
    )
  })

  it('confirms a main model apply with a success notification', async () => {
    clearNotifications()
    setModelAssignment.mockResolvedValueOnce({
      ok: true,
      provider: 'nous',
      model: 'hermes-4',
      gateway_tools: [],
      stale_aux: []
    })

    renderModelSettings()
    await waitFor(() => expect(getGlobalModelInfo).toHaveBeenCalled())

    fireEvent.click(await screen.findByRole('button', { name: 'Apply' }))

    await waitFor(() =>
      expect($notifications.get()).toContainEqual(
        expect.objectContaining({
          kind: 'success',
          title: 'Main model updated',
          message: 'New sessions will use hermes-4.'
        })
      )
    )
  })

  it('finishes a save and a model refresh that a language change interrupts', async () => {
    $activeGatewayProfile.set('default')
    const save = deferred<unknown>()
    const live = deferred<unknown>()
    const nous = { name: 'Nous', slug: 'nous', models: ['hermes-4', 'hermes-4-mini'], authenticated: true }
    setModelAssignment.mockReturnValueOnce(save.promise)
    getGlobalModelOptions.mockImplementation((opts?: { refresh?: boolean }) =>
      opts?.refresh ? live.promise : Promise.resolve({ providers: [nous] })
    )
    const onMainModelChanged = vi.fn()

    const SwitchLanguage = () => {
      const { setLocale } = useI18n()

      return <button onClick={() => void setLocale('zh')}>switch language</button>
    }

    render(
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
            <SwitchLanguage />
            <ModelSettings onMainModelChanged={onMainModelChanged} />
          </QueryClientProvider>
        </I18nProvider>
      </MemoryRouter>
    )
    fireEvent.click(
      await screen.findByRole('button', { name: resolveTranslations('en').shell.modelMenu.refreshModels })
    )
    fireEvent.click(screen.getByRole('button', { name: 'Apply' }))
    await waitFor(() => expect(setModelAssignment).toHaveBeenCalled())
    fireEvent.click(screen.getByRole('button', { name: 'switch language' }))
    await screen.findAllByRole('button', { name: resolveTranslations('zh').settings.model.resetAllToMain })

    getGlobalModelInfo.mockResolvedValue({ provider: 'nous', model: 'hermes-4-mini' })
    await act(async () => save.resolve({ ok: true, provider: 'nous', model: 'hermes-4-mini', gateway_tools: [] }))
    await waitFor(() => expect(onMainModelChanged).toHaveBeenCalledExactlyOnceWith('nous', 'hermes-4-mini'))
    expect($notifications.get()).toContainEqual(expect.objectContaining({ kind: 'success' }))

    await act(async () => live.reject(new Error('Catalog unavailable')))
    expect(await screen.findByText('Catalog unavailable')).toBeTruthy()
  })

  it.each(['cached', 'live'])(
    'selects a model if only the live refresh answers and the %s request settles first',
    async first => {
      const row = {
        name: 'OpenAI',
        slug: 'openai',
        models: [] as string[],
        authenticated: false,
        auth_type: 'api_key',
        key_env: 'OPENAI_API_KEY'
      }
      const live = deferred<unknown>()
      const cached = deferred<unknown>()
      getGlobalModelInfo.mockResolvedValue({ provider: 'openai', model: '' })
      getRecommendedDefaultModel.mockResolvedValue({ provider: 'openai', model: '', free_tier: null })
      getGlobalModelOptions
        .mockResolvedValueOnce({ providers: [row] })
        .mockReturnValueOnce(cached.promise)
        .mockReturnValueOnce(live.promise)
      renderModelSettings()

      fireEvent.change(await screen.findByPlaceholderText('Paste OPENAI_API_KEY'), { target: { value: 'fixture' } })
      fireEvent.click(screen.getByRole('button', { name: 'Activate' }))
      await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalledTimes(2))
      fireEvent.click(screen.getByRole('button', { name: resolveTranslations('en').shell.modelMenu.refreshModels }))
      const fail = () => act(async () => cached.reject(new Error('Catalog unavailable')))
      if (first === 'cached') {
        await fail()
      }
      await act(async () => live.resolve({ providers: [{ ...row, authenticated: true, models: ['gpt-live'] }] }))
      if (first === 'live') {
        await fail()
      }

      await waitFor(() => expect(screen.getByRole('combobox', { name: 'Model' }).textContent).toContain('gpt-live'))
      expect(screen.queryByText('Catalog unavailable')).toBeNull()
    }
  )

  it.each([
    ['repaints the live model for the active agent', 'default', 1],
    ['leaves the live model alone for another agent', 'research', 0]
  ])('%s after an owner-scoped main apply', async (_label, profile, repaints) => {
    $activeGatewayProfile.set('default')
    const onMainModelChanged = vi.fn()

    render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <SettingsOwnerContext.Provider value={{ connectionId: 'local', profile }}>
            <ModelSettings onMainModelChanged={onMainModelChanged} />
          </SettingsOwnerContext.Provider>
        </QueryClientProvider>
      </MemoryRouter>
    )

    fireEvent.click(await screen.findByRole('button', { name: 'Apply' }))

    await waitFor(() => expect(setModelAssignment).toHaveBeenCalled())
    await waitFor(() => expect($notifications.get()).toContainEqual(expect.objectContaining({ kind: 'success' })))
    expect(onMainModelChanged).toHaveBeenCalledTimes(repaints)
  })

  it.each(['zh'] as const)('localizes stale auxiliary warnings in %s without resetting assignments', async locale => {
    getAuxiliaryModels.mockResolvedValueOnce({
      main: { provider: 'nous', model: 'hermes-4' },
      tasks: [{ task: 'curator', provider: 'openrouter', model: 'fixture-model', base_url: '' }]
    })
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale={locale}>
          <QueryClientProvider client={client}>
            <ModelSettings />
          </QueryClientProvider>
        </I18nProvider>
      </MemoryRouter>
    )
    expect(await screen.findByText(/仍由/)).toBeTruthy()
    expect(screen.getByText('openrouter')).toBeTruthy()
    expect(
      screen.getAllByRole('button', { name: resolveTranslations(locale).settings.model.resetAllToMain }).length
    ).toBeGreaterThan(0)
    expect(screen.queryByText(/still run on/)).toBeNull()
    expect(setModelAssignment).not.toHaveBeenCalled()
    client.clear()
  })

  it('does not warn when an aux slot uses the main alias', async () => {
    getAuxiliaryModels.mockResolvedValueOnce({
      main: { provider: 'nous', model: 'hermes-4' },
      tasks: [{ task: 'vision', provider: 'main', model: 'kimi-k3', base_url: '' }]
    })

    renderModelSettings()
    await screen.findAllByRole('button', { name: 'Set to main' })

    // 'main' is a backend-supported alias that tracks the active main provider
    // (auxiliary_client._normalize_aux_provider) — it can never be a stale pin. #97310
    expect(screen.queryByText(/still run on/)).toBeNull()
  })

  it('does not flag an aux slot pinned to a local/LAN endpoint and shows its base_url', async () => {
    getAuxiliaryModels.mockResolvedValueOnce({
      main: { provider: 'ollama-cloud', model: 'glm-5.3-flash' },
      tasks: [
        {
          task: 'title_generation',
          provider: 'openai',
          model: 'llama3.2:3b',
          base_url: 'http://byron.local:11434/v1',
          local_endpoint: true
        },
        {
          task: 'vision',
          provider: 'openai',
          model: 'gpt-4o-mini',
          base_url: 'https://api.example.com/v1',
          local_endpoint: false
        }
      ]
    })

    renderModelSettings()

    // The public custom endpoint still bills a provider, so the banner stays —
    // but it names only that one task, not the free LAN pin.
    expect(await screen.findByText(/1 auxiliary task \(/)).toBeTruthy()
    // The row shows where the pinned task actually points.
    expect(screen.getByText(/http:\/\/byron\.local:11434\/v1/)).toBeTruthy()
  })
})

describe('ModelSettings provider switch', () => {
  // #59063: a provider's model list is per-provider. Switching must not carry
  // the previous provider's model over (ModelSelect's withActive() would keep
  // painting it), and an empty freshly-selected custom provider must be probed
  // via a refresh-scoped options fetch rather than left at 0 models.
  it('clears the selected model when the user switches provider', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true },
        {
          name: 'Custom endpoint',
          slug: 'custom:lab',
          api_url: 'http://10.0.0.2:8080/v1',
          is_user_defined: true,
          source: 'user-config',
          models: ['gemma-4-12b-omni'],
          authenticated: true
        }
      ]
    })

    renderModelSettings()
    await screen.findAllByRole('combobox')

    // The model select paints the current provider's model.
    expect(await screen.findByText('hermes-4')).toBeTruthy()

    // Switch provider through the main selector (first combobox opens the
    // provider dropdown).
    fireEvent.click(screen.getAllByRole('combobox')[0])
    fireEvent.click(await screen.findByRole('option', { name: /Custom endpoint/ }))

    // The previous provider's model must not carry over.
    await waitFor(() => expect(screen.queryByText('hermes-4')).toBeNull())
  })

  it('probes an empty custom provider with a refresh-scoped options fetch on switch', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true },
        {
          name: 'Lab',
          slug: 'custom:lab',
          api_url: 'http://10.0.0.2:8080/v1',
          is_user_defined: true,
          source: 'user-config',
          models: [],
          authenticated: true
        }
      ]
    })

    renderModelSettings()
    await screen.findAllByRole('combobox')

    // The refresh-scoped fetch repopulates the empty provider's models.
    getGlobalModelOptions.mockResolvedValueOnce({
      providers: [
        { name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true },
        {
          name: 'Lab',
          slug: 'custom:lab',
          api_url: 'http://10.0.0.2:8080/v1',
          is_user_defined: true,
          source: 'user-config',
          models: ['gemma-4-12b-omni'],
          authenticated: true
        }
      ]
    })

    fireEvent.click(screen.getAllByRole('combobox')[0])
    fireEvent.click(await screen.findByRole('option', { name: /Lab/ }))

    await waitFor(() => {
      // refresh-scoped, not the plain read the mount effect already made
      expect(getGlobalModelOptions).toHaveBeenCalledWith({ refresh: true }, undefined)
    })

    // The refreshed catalog repopulates the empty provider's models: open the
    // model select and the discovered model is offered.
    fireEvent.click(screen.getAllByRole('combobox')[1])
    expect(await screen.findByRole('option', { name: 'gemma-4-12b-omni' })).toBeTruthy()
  })
})

describe('ModelSettings Refresh models', () => {
  const catalog = (models: string[]) => ({
    providers: [{ name: 'CommandCode', slug: 'commandcode', models, authenticated: true }]
  })

  it('lists models the provider reports now, in the open list, and leaves the pick alone', async () => {
    getGlobalModelInfo.mockResolvedValue({ provider: 'commandcode', model: 'gpt-5.5' })
    getGlobalModelOptions.mockImplementation(async (opts?: { refresh?: boolean }) =>
      catalog(opts?.refresh ? ['gpt-5.5', 'meta/muse-ember-1.1'] : ['gpt-5.5'])
    )

    renderModelSettings()
    const [, model] = await screen.findAllByRole('combobox')
    fireEvent.click(model)
    expect(screen.queryByRole('option', { name: 'meta/muse-ember-1.1' })).toBeNull()
    fireEvent.click(await screen.findByRole('option', { name: 'Refresh models' }))

    // No reopening: the refreshed models land in the list the user is looking at.
    fireEvent.click(await screen.findByRole('option', { name: 'meta/muse-ember-1.1' }))
    await waitFor(() => expect(screen.queryByRole('option', { name: 'Refresh models' })).toBeNull())
    expect(screen.getAllByRole('combobox')[1].textContent).toContain('meta/muse-ember-1.1')
    expect(setModelAssignment).not.toHaveBeenCalled()
  })

  it('keeps the refreshed list when a page read that started earlier answers last', async () => {
    getGlobalModelInfo.mockResolvedValue({ provider: 'commandcode', model: 'gpt-5.5' })
    let answerOld: (value: unknown) => void = () => undefined
    let plainReads = 0
    getGlobalModelOptions.mockImplementation(async (opts?: { refresh?: boolean }) => {
      if (opts?.refresh) {
        return catalog(['gpt-5.5', 'gpt-5.6', 'meta/muse-ember-1.1'])
      }

      plainReads += 1

      // The read an Apply starts is the slow one.
      return plainReads === 1 ? catalog(['gpt-5.5', 'gpt-5.6']) : new Promise(resolve => (answerOld = resolve))
    })
    setModelAssignment.mockResolvedValue({ ok: true, provider: 'commandcode', model: 'gpt-5.6' })

    renderModelSettings()
    fireEvent.click((await screen.findAllByRole('combobox'))[1])
    fireEvent.click(await screen.findByRole('option', { name: 'gpt-5.6' }))
    fireEvent.click(screen.getByRole('button', { name: 'Apply' }))
    await waitFor(() => expect(plainReads).toBe(2))

    fireEvent.click(screen.getAllByRole('combobox')[1])
    fireEvent.click(await screen.findByRole('option', { name: 'Refresh models' }))
    await screen.findByRole('option', { name: 'meta/muse-ember-1.1' })
    await act(async () => answerOld(catalog(['gpt-5.5', 'gpt-5.6'])))
    expect(screen.getByRole('option', { name: 'meta/muse-ember-1.1' })).toBeTruthy()
  })
})

describe('ModelSettings MoA preset editor', () => {
  const moaConfig = () => ({
    default_preset: 'default',
    active_preset: '',
    presets: {
      default: {
        reference_models: [
          { provider: 'nous', model: 'hermes-4' },
          { provider: 'openrouter', model: 'deepseek/deepseek-v4-pro' }
        ],
        aggregator: { provider: 'openrouter', model: 'anthropic/claude-opus-4.8' },
        reference_temperature: 0,
        aggregator_temperature: 0,

        enabled: true
      }
    },
    reference_models: [
      { provider: 'nous', model: 'hermes-4' },
      { provider: 'openrouter', model: 'deepseek/deepseek-v4-pro' }
    ],
    aggregator: { provider: 'openrouter', model: 'anthropic/claude-opus-4.8' },
    reference_temperature: 0,
    aggregator_temperature: 0,

    enabled: true
  })

  beforeEach(() => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          name: 'Nous',
          slug: 'nous',
          models: ['hermes-4', 'hermes-4-mini'],
          authenticated: true,
          capabilities: { 'hermes-4': { reasoning: true, fast: true } }
        },
        {
          name: 'OpenRouter',
          slug: 'openrouter',
          models: ['deepseek/deepseek-v4-pro', 'anthropic/claude-opus-4.8'],
          authenticated: true
        }
      ]
    })
    getMoaModels.mockResolvedValue(moaConfig())
    saveMoaModels.mockImplementation((body: unknown) => Promise.resolve(body))
  })

  it.each(['zh'] as const)(
    'localizes MoA preset and reference controls in %s without changing their saved identities',
    async locale => {
      const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
      const m = resolveTranslations(locale).settings.model
      render(
        <MemoryRouter>
          <I18nProvider configClient={null} initialLocale={locale}>
            <QueryClientProvider client={client}>
              <ModelSettings subpage="moa" />
            </QueryClientProvider>
          </I18nProvider>
        </MemoryRouter>
      )
      expect(m.moaDescription).not.toBe(resolveTranslations('en').settings.model.moaDescription)
      expect(m.moaReferenceHint).not.toBe(resolveTranslations('en').settings.model.moaReferenceHint)
      expect(m.moaAggregatorBilled).not.toBe(resolveTranslations('en').settings.model.moaAggregatorBilled)
      await screen.findByText(m.moaDescription)
      expect(screen.getByText(m.moaReferenceTitle(1))).toBeTruthy()
      expect(screen.getByText(m.moaAggregator)).toBeTruthy()
      expect(screen.getByRole('button', { name: m.moaAddReference })).toBeTruthy()
      expect(screen.getByRole('button', { name: m.moaSetDefault })).toBeTruthy()
      expect(screen.getByPlaceholderText(m.moaNewPresetPlaceholder)).toBeTruthy()
      fireEvent.click(screen.getByRole('switch', { name: m.moaReferenceToggle(true, 1) }))
      expect(screen.getByRole('switch', { name: m.moaReferenceToggle(false, 1) }).getAttribute('aria-checked')).toBe(
        'false'
      )
      await waitFor(() => expect(saveMoaModels).toHaveBeenCalled())
      const saved = saveMoaModels.mock.calls.at(-1)![0] as ReturnType<typeof moaConfig>
      expect(saved.default_preset).toBe('default')
      expect(saved.presets.default.reference_models[0]).toMatchObject({
        provider: 'nous',
        model: 'hermes-4',
        enabled: false
      })
    }
  )

  async function openReferenceEditor() {
    renderModelSettings()
    expect(await screen.findByText('Reference 1')).toBeTruthy()
  }

  function slotSelects() {
    // Combobox order in the MoA section (last 7 on the page): preset select,
    // then provider+model per reference (2 refs), then aggregator
    // provider+model. Reference 1's pair is therefore at -6 / -5.
    const all = screen.getAllByRole('combobox')

    return { ref1Provider: all.at(-6)!, ref1Model: all.at(-5)! }
  }

  it('saves once the model pick completes the slot', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      await openReferenceEditor()

      fireEvent.click(slotSelects().ref1Provider)
      fireEvent.click(await screen.findByRole('option', { name: 'OpenRouter' }))
      await vi.advanceTimersByTimeAsync(700)

      fireEvent.click(slotSelects().ref1Model)
      fireEvent.click(await screen.findByRole('option', { name: 'anthropic/claude-opus-4.8' }))
      await vi.advanceTimersByTimeAsync(700)

      expect(saveMoaModels).toHaveBeenCalledTimes(1)
      const sent = saveMoaModels.mock.calls[0][0] as ReturnType<typeof moaConfig>
      expect(sent.presets.default.reference_models[0]).toEqual({
        provider: 'openrouter',
        model: 'anthropic/claude-opus-4.8'
      })
      // The untouched slots ride along unchanged — nothing reverts to defaults.
      expect(sent.presets.default.reference_models[1]).toEqual({
        provider: 'openrouter',
        model: 'deepseek/deepseek-v4-pro'
      })
      expect(sent.presets.default.aggregator).toEqual({
        provider: 'openrouter',
        model: 'anthropic/claude-opus-4.8'
      })
    } finally {
      vi.useRealTimers()
    }
  })

  it('autosaves the selected preset when its enabled switch is toggled', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      await openReferenceEditor()

      fireEvent.click(screen.getByRole('switch', { name: 'Enabled' }))
      await vi.advanceTimersByTimeAsync(700)

      expect(saveMoaModels).toHaveBeenCalledWith(
        expect.objectContaining({
          presets: expect.objectContaining({
            default: expect.objectContaining({ enabled: false })
          })
        })
      )
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('ModelSettings MoA slots on providers that are not set up', () => {
  const en = resolveTranslations('en').settings.model

  // The stock preset shape: one advisor on the provider that is set up, the
  // other advisor and the aggregator on one that is not.
  const preset = {
    reference_models: [
      { provider: 'nous', model: 'hermes-4' },
      { provider: 'openrouter', model: 'deepseek/deepseek-v4-pro' }
    ],
    aggregator: { provider: 'openrouter', model: 'anthropic/claude-opus-4.8' },
    enabled: true
  }

  const nous = { name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true }
  // The setup skeleton the backend lists for a provider that is not connected.
  const skeleton = (slug: string, name: string, auth_type = 'api_key') => ({
    name,
    slug,
    models: [],
    authenticated: false,
    source: 'canonical',
    auth_type
  })

  // The page's own request lists connected providers only; the verdict comes from
  // the second request, which also lists the ones that are not connected.
  function answer(status: unknown[] | Error, page: unknown[] = [nous]) {
    getGlobalModelOptions.mockResolvedValue({ providers: page })

    if (status instanceof Error) {
      getUnconfiguredModelOptions.mockRejectedValue(status)
    } else {
      getUnconfiguredModelOptions.mockResolvedValue({ providers: status })
    }
  }

  beforeEach(() => {
    answer([nous, skeleton('openrouter', 'OpenRouter')])
    getMoaModels.mockResolvedValue({ default_preset: 'default', active_preset: '', presets: { default: preset } })
  })

  afterEach(() => act(() => $shellChoice.set(null)))

  function renderMoa() {
    function Location() {
      const location = useLocation()

      return <output data-testid="route">{`${location.pathname}${location.search}`}</output>
    }

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <MemoryRouter initialEntries={['/settings?tab=config:model&page=moa']}>
        <QueryClientProvider client={client}>
          <ModelSettings subpage="moa" />
          <Location />
        </QueryClientProvider>
      </MemoryRouter>
    )

    return client
  }

  const row = (title: string) => within(screen.getByText(title).closest<HTMLElement>('[data-slot="settings-row"]')!)

  async function settled() {
    expect(await screen.findByText(en.moaAggregator)).toBeTruthy()
    await waitFor(() => expect(getUnconfiguredModelOptions).toHaveBeenCalled())
    await act(async () => {})
  }

  it('marks each slot on a provider listed as not connected, including the aggregator, and links to Providers', async () => {
    act(() => $shellChoice.set(true))
    renderMoa()

    await waitFor(() => expect(row(en.moaAggregator).queryByText(en.moaNotConnected)).toBeTruthy())
    expect(row('Reference 1').queryByText(en.moaNotConnected)).toBeNull()
    expect(row('Reference 1').queryByRole('button', { name: en.moaOpenProviders })).toBeNull()
    expect(row('Reference 2').queryByText(en.moaNotConnected)).toBeTruthy()
    // The page's own catalog request is unchanged; the verdict has its own request.
    expect(getGlobalModelOptions.mock.calls).toEqual([[undefined, undefined]])
    expect(getUnconfiguredModelOptions.mock.calls).toEqual([[{ includeUnconfigured: true }, undefined]])

    fireEvent.click(row('Reference 2').getByRole('button', { name: en.moaOpenProviders }))
    expect(screen.getByTestId('route').textContent).toBe('/settings?tab=providers')
    // The saved preset is shown as it is, never rewritten.
    expect(saveMoaModels).not.toHaveBeenCalled()
  })

  it.each([
    ['the provider is excluded from the picker', 'openrouter', [nous]],
    [
      'the slot names an alias the app cannot match',
      'google',
      [nous, { ...nous, slug: 'gemini', name: 'Google AI Studio' }]
    ],
    [
      'the slot spells a connected provider in upper case',
      'OPENROUTER',
      [nous, { ...nous, slug: 'openrouter', name: 'OpenRouter' }]
    ],
    ['the slot is the generic custom endpoint on a fresh home', 'custom', [nous, skeleton('custom', 'custom')]],
    [
      'the slot is the generic custom endpoint on the managed local server',
      'custom',
      [nous, { ...skeleton('custom', 'custom'), models: ['Local-A'], source: 'configured-current' }]
    ],
    [
      'the slot is a local provider that needs no account',
      'llamacpp',
      [nous, { name: 'Local', slug: 'llamacpp', models: ['Local-A'], authenticated: true, auth_type: 'local' }]
    ],
    [
      'the not-connected row names no credential setup',
      'openrouter',
      [nous, { ...skeleton('openrouter', 'OpenRouter'), auth_type: undefined }]
    ],
    // Rows as the server lists them for credentials the Providers page cannot collect.
    [
      'the provider uses cloud SDK credentials (Bedrock, IAM role)',
      'bedrock',
      [nous, skeleton('bedrock', 'AWS Bedrock', 'aws_sdk')]
    ],
    [
      'the provider uses ambient credentials (Vertex, ADC)',
      'vertex',
      [nous, skeleton('vertex', 'Google Vertex AI', 'vertex')]
    ]
  ])('flags no working slot when %s', async (_case, provider, status) => {
    answer(status)
    getMoaModels.mockResolvedValue({
      default_preset: 'default',
      active_preset: '',
      presets: { default: { ...preset, aggregator: { provider, model: 'demo' } } }
    })
    act(() => $shellChoice.set(true))
    renderMoa()
    await settled()

    expect(row(en.moaAggregator).queryByText(en.moaNotConnected)).toBeNull()
  })

  it.each([
    ['the verdict request failed', true, () => answer(new Error('catalog unreachable'))],
    ['the verdict request is empty', true, () => answer([])],
    ['the shell is classic', false, () => {}]
  ])('flags no slot when %s, and the slot pickers still work', async (_case, portal, arrange) => {
    arrange()
    act(() => $shellChoice.set(portal))
    renderMoa()

    expect(await screen.findByText(en.moaAggregator)).toBeTruthy()
    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())
    await act(async () => {})
    expect(screen.queryByText(en.moaNotConnected)).toBeNull()
    expect(screen.queryByRole('button', { name: en.moaOpenProviders })).toBeNull()
    expect(getUnconfiguredModelOptions).toHaveBeenCalledTimes(portal ? 1 : 0)
    expect(
      row(en.moaAggregator)
        .getAllByRole('combobox')
        .every(box => !box.hasAttribute('disabled'))
    ).toBe(true)
  })

  it('withdraws the verdict when the latest verdict request fails', async () => {
    act(() => $shellChoice.set(true))
    renderMoa()
    await screen.findAllByText(en.moaNotConnected)

    answer(new Error('catalog unreachable'))
    await act(async () => profileSwitchHandler?.())

    await waitFor(() => expect(screen.queryByText(en.moaNotConnected)).toBeNull())
  })

  it('marks the stock preset on a fresh install with the state, not a verdict', async () => {
    answer([
      nous,
      skeleton('openai-codex', 'ChatGPT or Codex Subscription', 'oauth_external'),
      skeleton('openrouter', 'OpenRouter')
    ])
    getMoaModels.mockResolvedValue({
      default_preset: 'default',
      active_preset: '',
      presets: {
        default: {
          ...preset,
          reference_models: [
            { provider: 'openai-codex', model: 'gpt-demo' },
            { provider: 'openrouter', model: 'deepseek/deepseek-v4-pro' }
          ]
        }
      }
    })
    act(() => $shellChoice.set(true))
    renderMoa()

    expect(await screen.findAllByText('Not connected')).toHaveLength(3)
    expect(screen.getAllByRole('button', { name: en.moaOpenProviders })).toHaveLength(3)
  })

  it('shows no mark while the re-read after activating a key is pending, then the new answer', async () => {
    const openrouter = { ...skeleton('openrouter', 'OpenRouter'), key_env: 'OPENROUTER_API_KEY' }
    answer([openrouter], [openrouter])
    getGlobalModelInfo.mockResolvedValue({ provider: 'openrouter', model: 'demo' })
    act(() => $shellChoice.set(true))
    render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <ModelSettings />
        </QueryClientProvider>
      </MemoryRouter>
    )
    await screen.findAllByText(en.moaNotConnected)

    let settle: (value: unknown) => void = () => {}
    getUnconfiguredModelOptions.mockImplementation(() => new Promise(resolve => (settle = resolve)))
    expect(screen.getByLabelText('Paste OpenRouter key')).toBe(screen.getByPlaceholderText('Paste OPENROUTER_API_KEY'))
    fireEvent.change(screen.getByPlaceholderText('Paste OPENROUTER_API_KEY'), { target: { value: 'fixture' } })
    fireEvent.click(screen.getByRole('button', { name: 'Activate' }))
    await waitFor(() => expect(getUnconfiguredModelOptions).toHaveBeenCalledTimes(2))

    expect(screen.queryByText(en.moaNotConnected)).toBeNull()
    await act(async () => settle({ providers: [openrouter] }))
    expect((await screen.findAllByText(en.moaNotConnected)).length).toBeGreaterThan(0)
  })

  it('re-reads the status when a provider is connected from the setup overlay', async () => {
    act(() => $shellChoice.set(true))
    const client = renderMoa()
    await screen.findAllByText(en.moaNotConnected)

    // The overlay's completion invalidates the model-options family (wiring.tsx onCompleted).
    answer([nous, { ...nous, slug: 'openrouter', name: 'OpenRouter' }])
    await act(async () => client.invalidateQueries({ queryKey: ['model-options'] }))

    await waitFor(() => expect(screen.queryByText(en.moaNotConnected)).toBeNull())
    expect(getUnconfiguredModelOptions).toHaveBeenCalledTimes(2)
  })

  it('reads the status only after the page has loaded its own catalog', async () => {
    // Both are full catalog builds on one backend; run together, the page's own read (and so its
    // skeleton) waits on the status build too.
    let loadPage: (value: unknown) => void = () => {}
    getGlobalModelOptions.mockImplementation(() => new Promise(resolve => (loadPage = resolve)))
    act(() => $shellChoice.set(true))
    renderMoa()
    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalled())
    await act(async () => {})

    expect(getUnconfiguredModelOptions).not.toHaveBeenCalled()
    await act(async () => loadPage({ providers: [nous] }))
    expect((await screen.findAllByText(en.moaNotConnected)).length).toBeGreaterThan(0)
    expect(getUnconfiguredModelOptions).toHaveBeenCalledTimes(1)
  })

  it('marks a slot whose provider lost its credentials but still lists its saved model', async () => {
    // The server's row for a configured provider with no credentials.
    answer([
      nous,
      {
        ...skeleton('openrouter', 'OpenRouter'),
        models: ['deepseek/deepseek-v4-pro'],
        source: 'configured-current',
        is_current: true
      }
    ])
    act(() => $shellChoice.set(true))
    renderMoa()

    await waitFor(() => expect(row(en.moaAggregator).queryByText(en.moaNotConnected)).toBeTruthy())
    expect(row('Reference 2').queryByText(en.moaNotConnected)).toBeTruthy()
  })

  it('saves a just-made edit when the link is followed before the autosave delay', async () => {
    saveMoaModels.mockImplementation(async (next: unknown) => next)
    act(() => $shellChoice.set(true))
    renderMoa()
    await screen.findAllByRole('button', { name: en.moaOpenProviders })

    fireEvent.click(screen.getByRole('switch', { name: 'Enabled' }))
    fireEvent.click(screen.getAllByRole('button', { name: en.moaOpenProviders })[0])

    expect(saveMoaModels).toHaveBeenCalledTimes(1)
    expect(saveMoaModels.mock.calls[0][0].presets.default.enabled).toBe(false)
    await new Promise(resolve => setTimeout(resolve, 700))
    expect(saveMoaModels).toHaveBeenCalledTimes(1)
  })

  it('returns to the Model page on Back after opening Providers from an agent page', async () => {
    function Back() {
      const navigate = useNavigate()

      return (
        <button onClick={() => void navigate(-1)} type="button">
          Back
        </button>
      )
    }

    function Location() {
      const location = useLocation()

      return <output data-testid="route">{`${location.pathname}${location.search}`}</output>
    }

    act(() => $shellChoice.set(true))
    render(
      <MemoryRouter initialEntries={['/home', '/agents/alpha?panel=settings&tab=config:model']} initialIndex={1}>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <ModelSettings agentLayout />
          <Location />
          <Back />
        </QueryClientProvider>
      </MemoryRouter>
    )

    fireEvent.click((await screen.findAllByRole('button', { name: en.moaOpenProviders }))[0])
    expect(screen.getByTestId('route').textContent).toMatch(/^\/agents\/alpha\?panel=settings&tab=\w+%3Aproviders$/)
    fireEvent.click(screen.getByRole('button', { name: 'Back' }))
    expect(screen.getByTestId('route').textContent).toBe('/agents/alpha?panel=settings&tab=config:model')
  })
})

describe('ModelSettings stale-aux banner dismissal', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  afterEach(() => {
    window.localStorage.clear()
  })

  const staleAux = {
    main: { provider: 'nous', model: 'hermes-4' },
    tasks: [{ task: 'vision', provider: 'alibaba', model: 'qwen3.6-flash', base_url: '' }]
  }

  it('hides the persistent stale-aux banner after acknowledging it, and re-arms when the main provider changes', async () => {
    getAuxiliaryModels.mockResolvedValue(staleAux)

    // First visit: the deliberate cross-provider pin surfaces the banner.
    renderModelSettings()
    expect(await screen.findByText(/still run on/)).toBeTruthy()
    fireEvent.click(
      await screen.findByRole('button', { name: resolveTranslations('en').settings.model.staleAuxDismiss })
    )

    await waitFor(() => expect(screen.queryByText(/still run on/)).toBeNull())

    // Second visit (fresh mount): the acknowledgement persists.
    cleanup()
    renderModelSettings()
    await waitFor(() => expect(getAuxiliaryModels).toHaveBeenCalled())
    await waitFor(() => expect(screen.queryByText(/still run on/)).toBeNull())

    // A main-provider switch re-arms the banner: the acknowledged
    // configuration no longer matches what is running.
    cleanup()
    getGlobalModelInfo.mockResolvedValue({ provider: 'openrouter', model: 'hermes-4' })
    renderModelSettings()
    expect(await screen.findByText(/still run on/)).toBeTruthy()
    // The dismiss affordance is offered again for the new configuration.
    expect(screen.getByRole('button', { name: resolveTranslations('en').settings.model.staleAuxDismiss })).toBeTruthy()
  })

  it('keeps the post-switch notice undismissable — it announces a change that just happened', async () => {
    setModelAssignment.mockResolvedValueOnce({
      ok: true,
      provider: 'openrouter',
      model: 'anthropic/claude-opus-4.7',
      gateway_tools: [],
      stale_aux: [{ task: 'compression', provider: 'nous', model: 'hermes-4' }]
    })

    renderModelSettings()
    await waitFor(() => expect(getGlobalModelInfo).toHaveBeenCalled())

    fireEvent.click(await screen.findByRole('button', { name: 'Apply' }))

    expect(await screen.findByText(/still run on/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: resolveTranslations('en').settings.model.staleAuxDismiss })).toBeNull()
  })
})

describe('ModelSettings agent layout', () => {
  it('shows a load failure without opening the closed model picker', async () => {
    getGlobalModelOptions.mockRejectedValueOnce(new Error('catalog unreachable'))

    render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <ModelSettings agentLayout />
        </QueryClientProvider>
      </MemoryRouter>
    )

    expect(await screen.findByText(/catalog unreachable/)).toBeTruthy()
    expect(screen.queryByRole('combobox', { name: 'Provider' })).toBeNull()
  })
})

describe('ModelSettings code-skew 503', () => {
  const skewError = new Error(
    'Error invoking remote method \'hermes:api\': Error: 503: {"detail":"Restart required: This process is running code from 08b4875f4a but the checkout on disk is now 48d2528066. The model picker would risk a stale-module crash — restart the Desktop-owned backend to load the new code (use Restart backend in Hermes Desktop, or quit and reopen the app)"}'
  )

  afterEach(() => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('unwraps the stale-backend 503 instead of dumping IPC JSON', async () => {
    getGlobalModelOptions.mockRejectedValueOnce(skewError)

    renderModelSettings()

    await waitFor(() => {
      expect(screen.getByText(/running old code after an update/i)).toBeTruthy()
    })
    expect(screen.getByRole('button', { name: 'Restart backend' })).toBeTruthy()
    expect(screen.queryByText(/hermes:api/)).toBeNull()
    expect(screen.queryByText(/systemctl/)).toBeNull()
  })

  it('keeps the restart button when an overlapping model refresh fails', async () => {
    const catalog = { providers: [{ name: 'Nous', slug: 'nous', models: ['hermes-4'], authenticated: true }] }
    const live = deferred<typeof catalog>()
    getGlobalModelOptions.mockResolvedValueOnce(catalog).mockReturnValueOnce(live.promise)
    setModelAssignment.mockRejectedValueOnce(skewError)

    renderModelSettings()
    fireEvent.click(
      await screen.findByRole('button', { name: resolveTranslations('en').shell.modelMenu.refreshModels })
    )
    fireEvent.click(screen.getAllByRole('button', { name: 'Set to main' })[0])
    await screen.findByRole('button', { name: 'Restart backend' })
    await act(async () => live.reject(new Error('Catalog unavailable')))

    expect(await screen.findByText('Catalog unavailable')).toBeTruthy()
    expect(screen.getByText(/running old code after an update/i)).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Restart backend' })).toBeTruthy()
  })

  it.each(['success', 'failure'])('ignores an old refresh %s after a backend restart', async outcome => {
    const recycleBackend = vi.fn().mockResolvedValue({ ok: true })
    ;(window as unknown as { hermesDesktop: { recycleBackend: typeof recycleBackend } }).hermesDesktop = {
      recycleBackend
    }
    const live = deferred<unknown>()
    const rows = (model: string) => ({
      providers: [{ name: 'Nous', slug: 'nous', models: [model], authenticated: true }]
    })
    getGlobalModelOptions
      .mockResolvedValueOnce(rows('start'))
      .mockReturnValueOnce(live.promise)
      .mockResolvedValue(rows('after-restart'))
    setModelAssignment.mockRejectedValueOnce(skewError)
    renderModelSettings()
    fireEvent.click(
      await screen.findByRole('button', { name: resolveTranslations('en').shell.modelMenu.refreshModels })
    )
    fireEvent.click(screen.getAllByRole('button', { name: 'Set to main' })[0])
    fireEvent.click(await screen.findByRole('button', { name: 'Restart backend' }))
    await waitFor(() => expect(getGlobalModelOptions).toHaveBeenCalledTimes(3))
    if (outcome === 'failure') {
      await act(async () => live.reject(new Error('old connection')))
    } else {
      await act(async () => live.resolve(rows('before-restart')))
    }
    expect(screen.queryByText('old connection')).toBeNull()
    fireEvent.click(screen.getByRole('combobox', { name: 'Model' }))
    expect(await screen.findByRole('option', { name: 'after-restart' })).toBeTruthy()
    expect(screen.queryByRole('option', { name: 'before-restart' })).toBeNull()
  })

  it('recycles the Desktop-owned backend and reloads the catalog', async () => {
    const recycleBackend = vi.fn().mockResolvedValue({ ok: true })

    ;(window as unknown as { hermesDesktop: { recycleBackend: typeof recycleBackend } }).hermesDesktop = {
      recycleBackend
    }

    getGlobalModelOptions.mockRejectedValueOnce(skewError)

    renderModelSettings()
    await waitFor(() => expect(screen.getByRole('button', { name: 'Restart backend' })).toBeTruthy())

    fireEvent.click(screen.getByRole('button', { name: 'Restart backend' }))

    await waitFor(() => expect(recycleBackend).toHaveBeenCalledWith(undefined))
    await waitFor(() => expect(getGlobalModelOptions.mock.calls.length).toBeGreaterThan(1))
  })
})
