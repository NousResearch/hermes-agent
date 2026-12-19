vi.mock('@/store/profile', async (): Promise<object> => {
  const { atom } = await import('nanostores')

  return { $activeGatewayProfile: atom<string>('default') }
})
vi.mock('@/store/session', async (): Promise<object> => {
  const { atom } = await import('nanostores')

  return { $connection: atom(null), $defaultReasoningEffort: atom<string>('') }
})

import type { QueryClient } from '@tanstack/react-query'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { registry } from '@/contrib/registry'
import { modelDisplayParts } from '@/lib/model-status-label'
import { queryClient } from '@/lib/query-client'
import { $customModels } from '@/store/custom-models'
import { $favoriteModels, favoriteModelKey, toggleFavoriteModel } from '@/store/favorite-models'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { localModelsKey, localModelsOwner } from '@/store/local-runtime-jobs'
import { setShowModelPricing } from '@/store/model-pricing'
import {
  $modelVisibilityOpen,
  $visibleModels,
  modelVisibilityKey,
  setModelVisibilityOpen,
  setVisibleModels
} from '@/store/model-visibility'
import { $defaultReasoningEffort } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import type { LocalRuntimeJob } from '@/types/hermes'

import { ModelCatalogMenu, ModelMenuCloseContext, type ModelMenuController } from './model-catalog-menu'
import { MODEL_MENU_ROW_AREA, type ModelMenuRowContribution } from './model-menu-row-decorations'

// Radix calls these on open; jsdom doesn't implement them.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const startManualProviderOAuth = vi.hoisted(() => vi.fn())
vi.mock('@/store/onboarding', () => ({ startManualProviderOAuth }))

const getGlobalModelOptions = vi.fn()
const closeMenu = vi.fn()

vi.mock('@/hermes', () => ({
  getGlobalModelOptions: (...args: unknown[]) => getGlobalModelOptions(...args),
  // The menu kicks the app-level job poller on mount; echo the store so a
  // poll can't wipe the jobs a test staged (the real backend is authority,
  // and here the store plays that part).
  getLocalModelsJobs: vi.fn(async () => {
    const { localModelsKey, localModelsOwner } = await import('@/store/local-runtime-jobs')
    const { queryClient } = await import('@/lib/query-client')

    return {
      jobs: [
        ...(queryClient.getQueryData<readonly LocalRuntimeJob[]>(localModelsKey(localModelsOwner(), 'jobs')) ?? [])
      ]
    }
  }),
  getLocalModelsStatus: vi.fn().mockResolvedValue({ loading: {} }),
  setApiRequestProfile: vi.fn()
}))

beforeEach((): void => {
  queryClient.clear()
  queryClient.setDefaultOptions({ queries: { ...queryClient.getDefaultOptions().queries, retry: false } })
  window.localStorage.clear()
  $visibleModels.set(null)
  $favoriteModels.set([])
  queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [])
  // These suites exercise the local-models rows, which ship behind --local.
  $localModelsEnabled.set(true)
  setModelVisibilityOpen(false)
  getGlobalModelOptions.mockResolvedValue({
    providers: [{ models: ['gemini-3.1-pro', 'gemini-2.5-flash'], name: 'Google', slug: 'google' }]
  })
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  // The backend mock echoes this snapshot; retire fixture jobs before jsdom
  // disappears so an in-flight app-level poll cannot schedule another tick.
  queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [])
  $defaultReasoningEffort.set('')
  $shellChoice.set(null)
  vi.clearAllMocks()
})

describe('model menu row decorations (MODEL_MENU_ROW_AREA)', () => {
  it('paints a contributed icon and badge in the row slots, skipping a throwing decorator', async () => {
    const dispose = [
      registry.register({
        area: MODEL_MENU_ROW_AREA,
        data: {
          decorate: () => {
            throw new Error('broken plugin')
          }
        } satisfies ModelMenuRowContribution,
        id: 'broken'
      }),
      registry.register({
        area: MODEL_MENU_ROW_AREA,
        data: {
          decorate: ({ model, provider }) =>
            model === 'gemini-3.1-pro' ? { badge: 'new', icon: <img alt="" data-testid={`mark-${provider}`} /> } : null
        } satisfies ModelMenuRowContribution,
        id: 'marks'
      })
    ]

    try {
      renderMenu()

      const row = (await screen.findByText('Gemini 3.1 Pro')).closest('[role="menuitem"]')!
      const icon = row.querySelector('[data-slot="model-menu-row-icon"]')

      expect(icon?.querySelector('[data-testid="mark-google"]')).toBeTruthy()
      expect(row.querySelector('[data-model-menu-row-badge]')?.textContent).toBe('new')

      // A decorator returning null leaves its row bare.
      const bare = screen.getByText('Gemini 2.5').closest('[role="menuitem"]')!

      expect(bare.querySelector('[data-slot="model-menu-row-icon"]')).toBeNull()
      expect(bare.querySelector('[data-model-menu-row-badge]')).toBeNull()
    } finally {
      dispose.forEach(release => release())
    }
  })
})

describe('the current row effort', () => {
  it('does not label the current model with the profile default before its session reports one (#79807)', async () => {
    $defaultReasoningEffort.set('ultra')
    renderMenu({ effortPending: true, model: 'gemini-2.5-flash', provider: 'google' })

    const row = (await screen.findByText('Gemini 2.5')).closest('[role="menuitem"]')!

    expect(row.textContent).not.toContain('Ultra')
    cleanup()

    renderMenu({ model: 'gemini-2.5-flash', provider: 'google' })

    const settled = (await screen.findByText('Gemini 2.5')).closest('[role="menuitem"]')!

    expect(settled.textContent).toContain('Ultra')
  })
})

describe('usage-window plan rows', () => {
  it('says a spent all-model allowance once, never as a note on every row', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          authenticated: true,
          models: ['example/model-b', 'example/model-free:free'],
          name: 'Nous',
          plan_usage: {
            gauges: [{ label: 'day', left_fraction: 0, scope: 'all', style: 'red' }],
            kind: 'usage_window'
          },
          slug: 'nous',
          usage_free_models: ['example/model-free:free'],
          usage_multipliers: { 'example/model-b': 3 }
        }
      ]
    })
    renderMenu({ model: 'example/model-free:free', provider: 'nous' })

    await screen.findByText('Free')
    // The gateway's multiplier in the old tag slot; no basis sent, so no basis line. A spent all-model
    // allowance shows once under the provider, not on each row.
    expect(screen.getByText('3×')).toBeTruthy()
    expect(screen.queryByText(/1× =/)).toBeNull()
    expect(screen.getByText('Daily limit reached', { exact: false })).toBeTruthy()
    expect(screen.queryByText('used up')).toBeNull()
  })

  it('shows the basis line once and words a top-tier limit once, never per row', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          authenticated: true,
          models: ['example/model-b', 'example/model-a', 'example/model-free:free'],
          name: 'Nous',
          plan_usage: {
            credits_pay: true,
            gauges: [
              { label: 'day', left_fraction: 0.5, scope: 'all', style: 'green' },
              { label: 'top_tier', left_fraction: 0, scope: 'top_tier', style: 'red' }
            ],
            kind: 'usage_window'
          },
          slug: 'nous',
          usage_basis: 'example/model-a',
          usage_basis_name: 'Model A',
          usage_free_models: ['example/model-free:free'],
          usage_multipliers: { 'example/model-a': 1, 'example/model-b': 0.5 },
          // Tier words: ignored.
          usage_levels: { 'example/model-b': 'top_tier' }
        }
      ]
    })
    renderMenu({ model: 'example/model-free:free', provider: 'nous' })

    await screen.findByText('0.5×')
    expect(screen.getByText('1×')).toBeTruthy()
    expect(screen.getAllByText('1× = Model A price')).toHaveLength(1)
    expect(screen.queryByText('Large')).toBeNull()
    expect(screen.queryByText('uses credits')).toBeNull()
    expect(screen.getByText('· Large models now use your credits (pay as you go)', { exact: false })).toBeTruthy()
  })
})

describe('usage-window plan sections', () => {
  it('a pinned current model the catalog omits goes under Other models, never under Recommended', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          authenticated: true,
          models: ['example/model-a', 'example/model-b'],
          name: 'Nous',
          plan_usage: {
            featured_model_ids: ['example/model-a'],
            gauges: [{ label: 'day', left_fraction: 0.5, scope: 'all', style: 'green' }],
            kind: 'usage_window'
          },
          slug: 'nous'
        }
      ]
    })
    renderMenu({ model: 'custom/model-x', provider: 'nous' })

    const recommended = await screen.findByText('Recommended')
    const other = screen.getByText('Other models')
    const pick = screen.getByText(/model[- ]a/i)
    const pinned = screen.getByText(/model[- ]x/i)
    const follows = (a: Element, b: Element) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING)

    expect(follows(recommended, pick)).toBe(true)
    expect(follows(pick, other)).toBe(true)
    expect(follows(other, pinned)).toBe(true)
  })
})

describe('the reasoning-effort badge (#51833)', () => {
  it('renders the effort as its own Badge chip beside the name, never inside it', async () => {
    renderMenu({ effort: 'high', model: 'gemini-2.5-flash', provider: 'google' })

    // The effort chip renders exactly "High" in its own Badge…
    const badge = await screen.findByText('High')

    expect(badge.textContent).toBe('High')
    expect(badge.getAttribute('data-slot')).toBe('badge')

    // …as a SIBLING of the truncating model-name span, so it can never read as
    // part of a differently-named model. The `-flash` variant tag is its own
    // chip between them (#118083); the name itself stays free of both.
    const nameSpan = badge.closest('[role="menuitem"]')?.querySelector('.truncate')

    expect(nameSpan?.className).toContain('truncate')
    expect(nameSpan?.contains(badge)).toBe(false)
    expect(nameSpan?.textContent?.toLowerCase()).toContain('gemini 2.5')
    expect(nameSpan?.textContent?.toLowerCase()).not.toContain('flash')
    expect(nameSpan?.textContent?.toLowerCase()).not.toContain('high')
  })

  it('drops the effort badge entirely when the model has no reasoning support', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          name: 'Google',
          slug: 'google',
          models: ['gemini-2.5-flash'],
          capabilities: { 'gemini-2.5-flash': { fast: false, reasoning: false } }
        }
      ]
    })

    renderMenu({ effort: 'high', model: 'gemini-2.5-flash', provider: 'google' })

    await screen.findByText('Gemini 2.5')

    await waitFor(() => {
      expect(screen.queryByText('High')).toBeNull()
      expect(screen.queryByText('Med')).toBeNull()
    })
  })
})

describe('persistent pooled usage (account_usage_policy display_mode: persistent)', () => {
  const pooled = {
    models: ['acme-model-a'],
    name: 'Acme Pooled',
    slug: 'acme-pooled',
    usage: { display_mode: 'persistent', on_demand: true, precision: 1, show_unavailable: true }
  }

  const detail = {
    model_shares: [
      { model_id: 'acme-model-a', percent: 60 },
      { model_id: 'acme-model-b', percent: 40 }
    ],
    on_demand: true,
    unavailable: false,
    windows: [{ label: 'Pooled allowance', resets_at: '2099-01-01T08:00:00Z', used_percent: 25.4 }]
  }

  function mockCatalog(rows: unknown[], usage: unknown) {
    getGlobalModelOptions.mockImplementation((opts: { pickerUsage?: boolean }) =>
      opts?.pickerUsage ? Promise.resolve(usage) : Promise.resolve({ providers: rows })
    )
  }

  function renderWithModal(modal: boolean) {
    const select = vi.fn()
    const onOpenChange = vi.fn()

    const controller: ModelMenuController = {
      applyPreset: vi.fn(),
      current: { effort: '', fast: false, model: '', provider: '' },
      presetFor: () => ({}),
      select,
      setOptions: vi.fn()
    }

    render(
      <QueryClientProvider client={queryClient}>
        <ModelMenuCloseContext.Provider value={closeMenu}>
          <DropdownMenu modal={modal} onOpenChange={onOpenChange} open>
            <DropdownMenuContent>
              <ModelCatalogMenu controller={controller} />
            </DropdownMenuContent>
          </DropdownMenu>
        </ModelMenuCloseContext.Provider>
      </QueryClientProvider>
    )

    return { onOpenChange, select }
  }

  const pickerUsageCalls = () =>
    getGlobalModelOptions.mock.calls.filter(([opts]) => (opts as { pickerUsage?: boolean })?.pickerUsage)

  it('makes no extra request for a Codex-only catalog and keeps its chip path', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['gpt-test'],
          name: 'OpenAI Codex',
          slug: 'openai-codex',
          usage: { windows: [{ label: 'Session', used_percent: 90.6 }] }
        }
      ]
    })
    renderMenu()
    expect(await screen.findByText('9% left')).toBeTruthy()
    expect(getGlobalModelOptions).toHaveBeenCalledTimes(1)
    expect(pickerUsageCalls()).toHaveLength(0)
    expect(screen.queryByText(/% remaining/)).toBeNull()
  })

  it.each([true, false])(
    'clicking inside the pinned popover and Close never dismisses the menu or selects (modal=%s)',
    async modal => {
      mockCatalog([pooled], { providers: [{ ...pooled, usage: { ...pooled.usage, ...detail } }] })
      const { onOpenChange, select } = renderWithModal(modal)
      const chip = await screen.findByText('74.6% remaining')
      fireEvent.click(chip)
      expect(await screen.findByText('25.4% used')).toBeTruthy()
      const popover = screen.getByText('25.4% used').closest<HTMLElement>('[role="dialog"][data-model-picker-portal="true"]')!
      expect(popover.className).toContain('pointer-events-auto')
      expect(within(popover).getByText('Share of usage by model')).toBeTruthy()
      expect(within(popover).getByText('60.0%')).toBeTruthy()

      for (const target of [popover, within(popover).getByText('Share of usage by model')]) {
        fireEvent.pointerDown(target)
        fireEvent.mouseDown(target)
        fireEvent.pointerUp(target)
        fireEvent.click(target)
      }

      expect(screen.getByText('25.4% used')).toBeTruthy()
      const close = within(popover).getByLabelText('Close')
      fireEvent.pointerDown(close)
      fireEvent.click(close)
      await waitFor(() => expect(screen.queryByText('25.4% used')).toBeNull())
      expect(onOpenChange).not.toHaveBeenCalledWith(false)
      expect(closeMenu).not.toHaveBeenCalled()
      expect(select).not.toHaveBeenCalled()
      expect(screen.getByText('Acme Pooled')).toBeTruthy()
      expect(pickerUsageCalls()).toHaveLength(1)
    }
  )

  it('keeps the chip and micro-bar on a collapsed group', async () => {
    mockCatalog([pooled], { providers: [{ ...pooled, usage: { ...pooled.usage, ...detail } }] })
    renderMenu()
    expect(await screen.findByText('74.6% remaining')).toBeTruthy()
    const rowsBefore = screen.getAllByRole('menuitem').length
    fireEvent.click(screen.getByText('Acme Pooled'))
    await waitFor(() => expect(screen.getAllByRole('menuitem').length).toBeLessThan(rowsBefore))
    expect(screen.getByText('74.6% remaining')).toBeTruthy()
  })

  it('says unavailable when the on-demand read fails, never a percentage', async () => {
    getGlobalModelOptions.mockImplementation((opts: { pickerUsage?: boolean }) =>
      opts?.pickerUsage ? Promise.reject(new Error('offline')) : Promise.resolve({ providers: [pooled] })
    )
    renderMenu()
    expect(await screen.findByText('Usage temporarily unavailable')).toBeTruthy()
    expect(screen.queryByText(/% remaining/)).toBeNull()
  })
})

describe('the Daybreak switch', () => {
  const codexCatalog = {
    providers: [
      {
        name: 'OpenAI Codex',
        slug: 'openai-codex',
        models: ['gpt-6-sol', 'gpt-6.1-sol'],
        capabilities: {
          'gpt-6-sol': { fast: true, reasoning: false, daybreak: true },
          'gpt-6.1-sol': { fast: true, reasoning: false }
        }
      }
    ]
  }

  const rowTexts = async () => {
    await waitFor(() =>
      expect(screen.queryAllByRole('menuitem').some(row => row.textContent?.includes('6.1'))).toBe(true)
    )

    return screen
      .queryAllByRole('menuitem')
      .map(row => row.textContent ?? '')
      .filter(text => /gpt-6/i.test(text))
  }

  it('labels only the models the account catalog lists while the profile switch is on', async () => {
    getGlobalModelOptions.mockResolvedValue(codexCatalog)
    renderMenu({}, { daybreak: { on: true, set: vi.fn() } })

    const rows = await rowTexts()

    expect(rows.filter(text => text.includes('Daybreak'))).toHaveLength(1)
    expect(rows.find(text => text.includes('Daybreak'))).toMatch(/gpt-6-sol/i)
  })

  it('never labels a row while the switch is off or on a surface without it', async () => {
    getGlobalModelOptions.mockResolvedValue(codexCatalog)
    renderMenu({}, { daybreak: { on: false, set: vi.fn() } })
    expect((await rowTexts()).some(text => text.includes('Daybreak'))).toBe(false)
    cleanup()

    renderMenu()
    expect((await rowTexts()).some(text => text.includes('Daybreak'))).toBe(false)
  })
})

// A minimal controller — these tests are about the CATALOG's own behaviour
// (what it lists, what it offers), not about what any host does with a pick.
function renderMenu(current: Partial<ModelMenuController['current']> = {}, host: Partial<ModelMenuController> = {}) {
  const select = vi.fn()

  const controller: ModelMenuController = {
    applyPreset: vi.fn(),
    current: { effort: '', fast: false, model: '', provider: '', ...current },
    presetFor: () => ({}),
    select,
    setOptions: vi.fn(),
    ...host
  }

  const client: QueryClient = queryClient

  render(
    <QueryClientProvider client={client}>
      <ModelMenuCloseContext.Provider value={closeMenu}>
        <DropdownMenu open>
          <DropdownMenuContent>
            <ModelCatalogMenu controller={controller} />
          </DropdownMenuContent>
        </DropdownMenu>
      </ModelMenuCloseContext.Provider>
    </QueryClientProvider>
  )

  return select
}

it('waits for the composer custom pick to commit before remembering it', async () => {
  const key = 'hermes.desktop.custom-models'
  const slug = 'queued-custom-model'
  const { promise: committed, resolve } = Promise.withResolvers<{ model: string; provider: string } | null>()
  const select = vi.fn(async () => ({ accepted: true, committed }))
  renderMenu({ model: 'gemini-2.5-flash', provider: 'google' }, { select })

  try {
    await screen.findByText('Gemini 2.5')
    const search = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.change(search, { target: { value: slug } })
    fireEvent.keyDown(search, { key: 'Enter' })
    await waitFor(() => expect(closeMenu).toHaveBeenCalled())
    expect(select).toHaveBeenCalledWith(slug, 'google', undefined)

    const storedWhileQueued = localStorage.getItem(key)
    await act(async () => resolve(null))

    expect(storedWhileQueued).toBeNull()
    expect(localStorage.getItem(key)).toBeNull()
  } finally {
    $customModels.set([])
    localStorage.removeItem(key)
  }
})

it.each([null, { model: 'google/guarded-custom-model', provider: 'google' }])(
  'remembers a guarded composer custom pick only after confirmation settles (%j)',
  async route => {
    const key = 'hermes.desktop.custom-models'
    const { promise, resolve } = Promise.withResolvers<typeof route>()
    const consumeConfirmCommit = vi.fn(() => promise)
    const select = vi.fn(async () => false)
    renderMenu({ model: 'gemini-2.5-flash', provider: 'google' }, { consumeConfirmCommit, select })

    try {
      await screen.findByText('Gemini 2.5')
      const search = screen.getByRole('textbox', { name: 'Search models' })
      fireEvent.change(search, { target: { value: 'guarded-custom-model' } })
      fireEvent.keyDown(search, { key: 'Enter' })
      await waitFor(() => expect(consumeConfirmCommit).toHaveBeenCalledWith({
        model: 'guarded-custom-model', provider: 'google'
      }))
      expect(localStorage.getItem(key)).toBeNull()

      await act(async () => resolve(route))
      expect($customModels.get()).toEqual(route ? [route] : [])
    } finally {
      $customModels.set([])
      localStorage.removeItem(key)
    }
  }
)

it('allows an active provider to reuse a custom ID saved on an expired provider', async () => {
  const model = 'claude-opus-5-5'
  const saved = { model, provider: 'anthropic' }
  $customModels.set([saved])
  getGlobalModelOptions.mockResolvedValue({ providers: [
    { models: [], name: 'Anthropic', slug: 'anthropic', reauth_required: true },
    { models: ['deepseek/v4'], name: 'Nous', slug: 'nous' }
  ] })
  const select = renderMenu()
  try {
    await screen.findByText('Sign in again')
    fireEvent.click(screen.getByText('Add custom model…'))
    fireEvent.change(screen.getByRole('textbox', { name: 'Search models' }), { target: { value: model } })
    expect(screen.queryByText(/custom model on Anthropic/)).toBeNull()
    fireEvent.click(screen.getByText(/custom model on Nous/))
    await waitFor(() => expect($customModels.get()).toEqual([saved, { model, provider: 'nous' }]))
    expect(select).toHaveBeenCalledWith(model, 'nous', undefined)
    expect(startManualProviderOAuth).not.toHaveBeenCalled()
  } finally {
    $customModels.set([])
  }
})

it.each(['click', 'keyboard'])('replaces expired models and favorites with a sign-in action via %s', async input => {
  $favoriteModels.set([favoriteModelKey('google-ai-ultra', 'gemini-3.1-pro')])
  getGlobalModelOptions.mockResolvedValue({ providers: [{ models: ['gemini-3.1-pro'], name: 'Google AI Ultra plan',
    reauth_email: 'test@gmail.com', reauth_required: true, slug: 'google-ai-ultra' }] })
  const select = renderMenu()
  const action = await screen.findByRole('menuitem', { name: /Session expired.*Sign in again/ })
  expect(action.textContent).toContain('test@gmail.com')
  expect(screen.queryByText('Gemini 3.1 Pro')).toBeNull()
  if (input === 'click') {
    fireEvent.click(action)
  } else {
    const search = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.change(search, { target: { value: 'google' } })
    fireEvent.keyDown(search, { key: 'Enter' })
  }
  expect(select).not.toHaveBeenCalled()
  expect(startManualProviderOAuth).toHaveBeenCalledWith('google-ai-ultra', expect.objectContaining({ profile: 'default' }))
})

// Curation is ONE global preference, so it belongs to the catalog rather than
// to whichever surface mounted it. If a host had to opt in, the composer and
// the kanban board would end up disagreeing about what "my models" means —
// which is exactly the drift extracting this component was meant to prevent.
describe('the catalog owns model curation', () => {
  it('honours the stored Edit Models shortlist', async () => {
    setVisibleModels(new Set([modelVisibilityKey('google', 'gemini-2.5-flash')]))

    renderMenu()

    await screen.findByText('Gemini 2.5')
    expect(screen.queryByText(/Gemini 3\.1 Pro/i)).toBeNull()
  })

  it('still finds a hidden model by search — curation narrows the default view, not the catalog', async () => {
    setVisibleModels(new Set([modelVisibilityKey('google', 'gemini-2.5-flash')]))

    renderMenu()
    await screen.findByText('Gemini 2.5')

    const input = screen.getByRole('textbox', { name: 'Search models' })

    fireEvent.change(input, { target: { value: 'gemini-3.1' } })

    await vi.waitFor(() => {
      // The fold makes this id-style query highlight the spaced label: the
      // row renders as <mark>Gemini 3.1</mark> + ' Pro'.
      expect(screen.getByText('Gemini 3.1', { selector: 'mark' })).toBeDefined()
    })
  })

  it('keeps Enter on the first search match when a refresh inserts a model above it', async () => {
    getGlobalModelOptions.mockResolvedValueOnce({
      providers: [{ models: ['gemini-2.5-flash'], name: 'Google', slug: 'google' }]
    })
    const select = renderMenu()
    await screen.findByText('Gemini 2.5')
    const input = screen.getByRole('textbox', { name: 'Search models' })

    fireEvent.change(input, { target: { value: 'gemini' } })
    await act(() => queryClient.invalidateQueries({ queryKey: ['model-options'] }))
    await screen.findByText(/3\.1 Pro/i)
    await act(async () => {
      fireEvent.keyDown(input, { key: 'Enter' })
    })

    expect(select).toHaveBeenCalledWith('gemini-2.5-flash', 'google', undefined)
  })

  it('offers Edit Models without the host wiring it up', async () => {
    renderMenu()
    await screen.findByText(/Gemini 3\.1 Pro/i)

    fireEvent.click(screen.getByText('Edit models…'))

    expect($modelVisibilityOpen.get()).toBe(true)
  })
})

// A star is a promise about the LIST: "keep this one where I can always reach
// it". That promise is what decides where a favorite paints — its own section
// at the top, and nowhere twice.
describe('the catalog owns favorite models', () => {
  it('lifts a favorite into the Favorites section above the provider groups', async () => {
    toggleFavoriteModel('google', 'gemini-2.5-flash')

    renderMenu()

    await screen.findByText(/Gemini 2\.5/i)

    const label = screen.getByText('Favorites')
    const googleHeading = screen.getByText('Google')

    expect(label.compareDocumentPosition(googleHeading) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  // The star's promise is visible at a glance: a favorite is a solid glyph, an
  // unfavorite an outline. The redesign's pixel set ships only the outline, so
  // the favorite must paint a distinct filled twin (#HADESK-385).
  it('draws a filled star for a favorite and the outline for the rest under the portal shell', async () => {
    $shellChoice.set(true)
    toggleFavoriteModel('google', 'gemini-2.5-flash')

    renderMenu()

    await screen.findByText('Favorites')

    const favorite = screen.getByRole('button', { name: 'Remove from favorites' }).querySelector('svg')!
    const plain = screen.getAllByRole('button', { name: 'Add to favorites' })[0].querySelector('svg')!

    expect(favorite.dataset.pixelIcon).toBe('star-filled')
    expect(plain.dataset.pixelIcon).toBe('star')
    // Different geometry, not merely a different class: the favorite is solid.
    expect(favorite.querySelector('path')?.getAttribute('d')).not.toBe(plain.querySelector('path')?.getAttribute('d'))
  })

  it('names each provider once over its favorites when the section mixes providers', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { models: ['gemini-3.1-pro', 'gemini-2.5-flash'], name: 'Google', slug: 'google' },
        { models: ['gemini-3.1-pro'], name: 'OpenRouter', slug: 'openrouter' }
      ]
    })
    // Starred out of provider order: the section still gathers each
    // provider's favorites under one label, in the order they were starred.
    toggleFavoriteModel('google', 'gemini-3.1-pro')
    toggleFavoriteModel('openrouter', 'gemini-3.1-pro')
    toggleFavoriteModel('google', 'gemini-2.5-flash')

    renderMenu()

    await screen.findByText('Favorites')

    const rows = screen.getAllByText(/Gemini (3\.1|2\.5)/).map(node => node.textContent)

    // One label per provider, never one per row, and each provider's
    // favorites sit together under it.
    expect(screen.getAllByText('Google')).toHaveLength(1)
    expect(screen.getAllByText('OpenRouter')).toHaveLength(1)
    expect(rows).toEqual(['Gemini 3.1 Pro', 'Gemini 2.5', 'Gemini 3.1 Pro'])
  })

  it('does not label the provider when every favorite shares one', async () => {
    toggleFavoriteModel('google', 'gemini-2.5-flash')

    renderMenu()

    await screen.findByText('Favorites')

    // Only Google's own group heading, never a label inside Favorites.
    expect(screen.getAllByText('Google')).toHaveLength(1)
  })

  it('does not also list a favorite under its provider', async () => {
    toggleFavoriteModel('google', 'gemini-2.5-flash')

    renderMenu()

    await screen.findByText('Favorites')

    // Listed once, under Favorites — not also down in Google's group.
    expect(screen.getAllByText(/Gemini 2\.5/i)).toHaveLength(1)
  })

  it('keeps a favorite whose provider is not connected without painting an empty section', async () => {
    $favoriteModels.set([favoriteModelKey('anthropic', 'claude-sonnet-4.6')])

    renderMenu()

    await screen.findByText(/Gemini 3\.1 Pro/i)
    expect(screen.queryByText('Favorites')).toBeNull()
  })

  // Curation and favorites are different questions: "which models do I
  // usually want listed" vs "which one do I want first". A star wins.
  it('shows a favorite the Edit Models shortlist hides', async () => {
    setVisibleModels(new Set([modelVisibilityKey('google', 'gemini-3.1-pro')]))
    toggleFavoriteModel('google', 'gemini-2.5-flash')

    renderMenu()

    await screen.findByText('Favorites')
    expect(screen.getAllByText(/Gemini 2\.5/i)).toHaveLength(1)
  })

  it('folds the section away while searching and lists the match in its provider place', async () => {
    toggleFavoriteModel('google', 'gemini-2.5-flash')

    renderMenu()
    await screen.findByText('Favorites')

    fireEvent.change(screen.getByRole('textbox', { name: 'Search models' }), { target: { value: 'gemini-2.5' } })

    // A query means "show me every match": the section folds and the match
    // paints in its provider's place. Still exactly once, still starred.
    await vi.waitFor(() => {
      expect(screen.queryByText('Favorites')).toBeNull()
    })

    expect(screen.getAllByText(/Gemini 2\.5/i)).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Remove from favorites' }).getAttribute('aria-pressed')).toBe('true')
  })

  // Starring is never a pick: the star, a shift-click on the row (the
  // sidebar's pin gesture) and Shift+Enter all toggle in place, the menu stays
  // open, and the same gesture on the moved row undoes it.
  it('the star, shift-click and Shift+Enter toggle a favorite without selecting or closing', async () => {
    const select = renderMenu()
    const key = favoriteModelKey('google', 'gemini-2.5-flash')
    const row = () => screen.getByText('Gemini 2.5').closest('[role="menuitem"]')!
    const star = () => row().querySelector('button[aria-pressed]')!

    await screen.findByText('Gemini 2.5')
    fireEvent.click(star())
    expect($favoriteModels.get()).toEqual([key])
    await screen.findByText('Favorites')

    fireEvent.click(row(), { shiftKey: true })
    expect($favoriteModels.get()).toEqual([])

    const search = screen.getByRole('textbox', { name: 'Search models' })

    fireEvent.change(search, { target: { value: 'gemini-2.5' } })
    await vi.waitFor(() => expect(screen.getAllByText(/Gemini 2\.5/i)).toHaveLength(1))
    fireEvent.keyDown(search, { key: 'Enter', shiftKey: true })
    expect($favoriteModels.get()).toEqual([key])

    expect(select).not.toHaveBeenCalled()
    expect(closeMenu).not.toHaveBeenCalled()
  })
})

describe('the current model the catalog omits (#57534)', () => {
  it.each([false, true])('shows the current Codex model in the menu only when listed (%s)', async listed => {
    const model = 'gpt-6.2-sol'

    getGlobalModelOptions.mockResolvedValue({
      providers: [{ models: listed ? ['gpt-6-sol', model] : ['gpt-6-sol'], name: 'OpenAI Codex', slug: 'openai-codex' }]
    })

    renderMenu({ model, provider: 'openai-codex' })

    await screen.findByText(modelDisplayParts('gpt-6-sol').name)
    expect(Boolean(screen.queryByText(modelDisplayParts(model).name)?.closest('[role="menuitem"]'))).toBe(listed)
  })

  it('renders the current model as a selectable row when the provider catalog lacks it', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [{ models: ['openai/gpt-4o-mini'], name: 'OpenRouter', slug: 'openrouter' }]
    })

    renderMenu({ model: 'qwen/qwen-2.5-72b-instruct', provider: 'openrouter' })

    // The current model paints as its own family row (humanized name), ahead
    // of the catalog's families, and stays selectable.
    const row = (await screen.findByText('Qwen 2.5 72B Instruct')).closest('[role="menuitem"]')!

    expect(row.textContent).toContain('Qwen 2.5 72B Instruct')
  })

  it.each(['openai-codex', 'review-proxy'])('keeps the current model for a custom endpoint named %s', async slug => {
    const model = 'gpt-6.2-sol'
    const provider = `custom:${slug}`

    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          aliases: [provider],
          api_url: 'https://proxy.example/v1',
          is_user_defined: true,
          models: ['gpt-6-sol'],
          name: 'Proxy',
          slug
        }
      ]
    })

    renderMenu({ model, provider })

    await screen.findByText(modelDisplayParts('gpt-6-sol').name)
    expect(screen.getByText(modelDisplayParts(model).name).closest('[role="menuitem"]')).not.toBeNull()
  })

  it('does not inject the current model into a provider that is not the current one', async () => {
    // current.provider has no row; the model must not leak into another group.
    getGlobalModelOptions.mockResolvedValue({
      providers: [{ models: ['openai/gpt-4o-mini'], name: 'OpenRouter', slug: 'openrouter' }]
    })

    renderMenu({ model: 'qwen/qwen-2.5-72b-instruct', provider: 'nous' })

    await screen.findByText('GPT-4o-mini')
    expect(screen.queryByText('Qwen 2.5 72B Instruct')).toBeNull()
  })
})

describe('in-flight local downloads', () => {
  const DOWNLOAD_JOB: LocalRuntimeJob = {
    job_id: 'dl1',
    kind: 'model-download',
    target: 'Qwen3.8 Flash Next (UD-Q4_K_XL)',
    model_id: 'qwen3.8-flash-next',
    status: 'running',
    phase: 'downloading',
    detail: '',
    total_bytes: 100,
    done_bytes: 41,
    percent: 41,
    error: null
  }

  it('shows a downloading model as a disabled progress row in its own Local group', async () => {
    // No llamacpp provider in the catalog (first-ever download).
    queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [DOWNLOAD_JOB])
    renderMenu()
    await screen.findByText(/Gemini 3\.1 Pro/i)

    const row = screen.getByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')

    expect(row).toBeTruthy()
    expect(screen.getByText('41%')).toBeTruthy()
    expect(row.closest('[role="menuitem"]')?.getAttribute('aria-disabled')).toBe('true')
  })

  it('shows the download inside the Local provider group when it exists', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { models: ['Qwen3.6-27B-UD-Q4_K_XL'], name: 'Local', slug: 'llamacpp' },
        { models: ['gemini-3.1-pro'], name: 'Google', slug: 'google' }
      ]
    })
    queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [DOWNLOAD_JOB])
    renderMenu()

    await screen.findByText(/Qwen3\.6 27B/i)
    expect(screen.getByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')).toBeTruthy()
    // One Local heading — the trailing fallback group must not double up.
    expect(screen.getAllByText('Local').length).toBe(1)
  })

  it('drops the placeholder row once the download settles', async () => {
    queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [DOWNLOAD_JOB])
    renderMenu()
    await screen.findByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')

    queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [
      { ...DOWNLOAD_JOB, status: 'done', phase: 'done' }
    ])
    await waitFor(() => {
      expect(screen.queryByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')).toBeNull()
    })
  })

  it('hides the local provider group and download rows without the --local flag (strict)', async () => {
    $localModelsEnabled.set(false)
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        { models: ['Qwen3.6-27B-UD-Q4_K_XL'], name: 'Local', slug: 'llamacpp' },
        { models: ['gemini-3.1-pro'], name: 'Google', slug: 'google' }
      ]
    })
    queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [DOWNLOAD_JOB])
    renderMenu()

    // Staged models exist and a download is running — none of it shows.
    await screen.findByText(/Gemini 3\.1 Pro/i)
    expect(screen.queryByText(/Qwen3\.6 27B/i)).toBeNull()
    expect(screen.queryByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')).toBeNull()
    expect(screen.queryByText('Local')).toBeNull()
  })
})

// A row shows its model's effort ("Gemini 3.1 Pro  Max"), which reads as a
// fixed model+effort combo unless the row also advertises that the effort is
// editable behind it. The caret is that advertisement, and ArrowRight is the
// way in for anyone not driving the menu with a mouse (#86966).
describe('the per-row options submenu is discoverable', () => {
  it('marks each model row as opening a submenu', async () => {
    renderMenu()

    const row = await screen.findByText(/Gemini 3\.1 Pro/i)
    const trigger = row.closest('[data-slot="dropdown-menu-sub-trigger"]')

    expect(trigger).not.toBeNull()
    expect(trigger?.querySelector('.codicon-chevron-right')).not.toBeNull()
  })

  it('opens the highlighted row with ArrowRight, so effort is reachable without a mouse', async () => {
    renderMenu()
    await screen.findByText(/Gemini 3\.1 Pro/i)

    const input = screen.getByRole('textbox', { name: 'Search models' })

    // Nothing is selected yet, so highlight the first row before opening it.
    fireEvent.keyDown(input, { key: 'ArrowDown' })
    fireEvent.keyDown(input, { key: 'ArrowRight' })

    expect(await screen.findByText('Effort')).not.toBeNull()
    expect(screen.getByRole('menuitemradio', { name: 'Extra High' })).not.toBeNull()
  })

  it('returns focus to the search field when the keyboard closes the sub again', async () => {
    renderMenu()
    await screen.findByText(/Gemini 3\.1 Pro/i)

    const input = screen.getByRole('textbox', { name: 'Search models' })

    fireEvent.keyDown(input, { key: 'ArrowDown' })
    fireEvent.keyDown(input, { key: 'ArrowRight' })
    await screen.findByText('Effort')

    // ArrowLeft, not Escape: inside a sub, Escape dismisses the whole menu.
    fireEvent.keyDown(screen.getByText('Effort'), { key: 'ArrowLeft' })

    await waitFor(() => expect(input.ownerDocument.activeElement).toBe(input))
  })

  // That round trip is owed by the row we opened and by no other. Once the
  // pointer takes the menu over, Radix closes the keyboard-opened sub without
  // handing focus back — reclaiming it there would pull focus out from under
  // an interaction already in progress.
  it('leaves focus alone when the pointer takes over from a keyboard-opened sub', async () => {
    renderMenu()
    await screen.findByText(/Gemini 3\.1 Pro/i)

    const input = screen.getByRole('textbox', { name: 'Search models' })

    fireEvent.keyDown(input, { key: 'ArrowDown' })
    fireEvent.keyDown(input, { key: 'ArrowRight' })
    await screen.findByText('Effort')

    // The row name no longer carries the variant (`-flash` is its own chip,
    // #118083), so target the truncating name span and walk up to the sub
    // trigger from there.
    const hovered = screen.getByText('Gemini 2.5').closest('[data-slot="dropdown-menu-sub-trigger"]')

    fireEvent.pointerMove(hovered as Element, { pointerType: 'mouse' })
    await waitFor(() => expect(hovered?.getAttribute('data-state')).toBe('open'))

    expect(input.ownerDocument.activeElement).not.toBe(input)
  })

  it('leaves ArrowRight to the search field while the caret is inside the query', async () => {
    renderMenu()
    await screen.findByText(/Gemini 3\.1 Pro/i)

    const input = screen.getByRole('textbox', { name: 'Search models' }) as HTMLInputElement

    fireEvent.change(input, { target: { value: 'gemini' } })
    input.setSelectionRange(0, 0)

    fireEvent.keyDown(input, { key: 'ArrowDown' })
    fireEvent.keyDown(input, { key: 'ArrowRight' })

    expect(screen.queryByText('Effort')).toBeNull()
  })
})

describe('the catalog renders per-model pricing', () => {
  beforeEach(() => setShowModelPricing(true))
  afterEach(() => setShowModelPricing(false))

  it('keeps prices out of the menu until the pricing setting is on', async () => {
    setShowModelPricing(false)
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['anthropic/claude-sonnet-5', 'nous/hermes-4'],
          name: 'Nous Portal',
          slug: 'nous',
          pricing: {
            'anthropic/claude-sonnet-5': { input: '$1.60', output: '$8.00', cache: '$0.16', free: false },
            'nous/hermes-4': { input: 'free', output: 'free', cache: null, free: true }
          }
        }
      ]
    })

    renderMenu()

    await screen.findByText('Sonnet 5')
    expect(screen.queryByText('$1.60/$8.00')).toBeNull()
    expect(screen.queryByText('free')).toBeNull()

    act(() => setShowModelPricing(true))
    await screen.findByText('$1.60/$8.00')
    expect(screen.getByText('free')).not.toBeNull()
  })

  it('adds per-Mtok prices beside the multiplier on a usage-window plan only when the setting is on', async () => {
    setShowModelPricing(false)
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          authenticated: true,
          models: ['example/model-b', 'example/model-free:free'],
          name: 'Nous',
          plan_usage: {
            gauges: [{ label: 'day', left_fraction: 0.5, scope: 'all', style: 'green' }],
            kind: 'usage_window'
          },
          pricing: {
            'example/model-b': { input: '$1.60', output: '$8.00', cache: null, free: false },
            'example/model-free:free': { input: 'Free', output: 'Free', cache: null, free: true }
          },
          slug: 'nous',
          usage_free_models: ['example/model-free:free'],
          usage_multipliers: { 'example/model-b': 3 }
        }
      ]
    })

    renderMenu()

    // Off (the default): the plan's multiplier stays and no price paints.
    await screen.findByText('3×')
    expect(screen.queryByText('$1.60/$8.00')).toBeNull()

    act(() => setShowModelPricing(true))

    await screen.findByText('$1.60/$8.00')
    // Both facts sit on the row: the plan multiplier never cedes the slot.
    expect(screen.getByText('3×')).toBeTruthy()
    // A free row is labelled once, by the multiplier chip — the price column does not repeat it.
    expect(screen.getAllByText(/^free$/i)).toHaveLength(1)
  })

  it('shows $/Mtok input/output and the sale tag when the provider ships pricing', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['anthropic/claude-sonnet-5'],
          name: 'Nous Portal',
          slug: 'nous',
          pricing: {
            'anthropic/claude-sonnet-5': {
              input: '$1.60',
              output: '$8.00',
              cache: '$0.16',
              free: false,
              discount_percent: 20
            }
          }
        }
      ]
    })

    renderMenu()

    await screen.findByText('$1.60/$8.00')
    expect(screen.queryByText('−20%')).not.toBeNull()
  })

  it('renders a free label for free-tier models', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['nous/hermes-4'],
          name: 'Nous Portal',
          slug: 'nous',
          pricing: {
            'nous/hermes-4': { input: 'free', output: 'free', cache: null, free: true }
          }
        }
      ]
    })

    renderMenu()

    await screen.findByText('free')
  })

  it('appends the cached-read rate next to the uncached input/output prices', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['anthropic/claude-sonnet-5'],
          name: 'Nous Portal',
          slug: 'nous',
          pricing: {
            'anthropic/claude-sonnet-5': {
              input: '$1.60',
              output: '$8.00',
              cache: '$0.16',
              free: false
            }
          }
        }
      ]
    })

    renderMenu()

    const prices = await screen.findByText('$1.60/$8.00')
    expect(prices.parentElement?.textContent).toContain('·$0.16')
    // The cached rate carries its own hover label naming it.
    expect(screen.getByTitle('cached read $0.16/Mtok')).not.toBeNull()
  })

  it('prices a collapsed -fast family from the fast sibling when the base id is unpriced', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['anthropic/claude-sonnet-5', 'anthropic/claude-sonnet-5-fast'],
          name: 'Nous Portal',
          slug: 'nous',
          pricing: {
            'anthropic/claude-sonnet-5-fast': {
              input: '$0.80',
              output: '$4.00',
              cache: null,
              free: false
            }
          }
        }
      ]
    })

    renderMenu()

    await screen.findByText('$0.80/$4.00')
  })

  it('renders no price span when the provider carries no pricing for the model', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['anthropic/claude-sonnet-5'],
          name: 'Nous Portal',
          slug: 'nous'
        }
      ]
    })

    renderMenu()

    // modelDisplayParts prettifies to the bare family name (vendor lives on
    // the provider group row), so the row reads "Sonnet 5", not "Claude
    // Sonnet 5".
    await screen.findByText('Sonnet 5')
    expect(screen.queryByText(/\/Mtok/)).toBeNull()
    expect(screen.queryByText('free')).toBeNull()
  })
})

describe('model rows give the name the free space', () => {
  beforeEach(() => setShowModelPricing(true))
  afterEach(() => setShowModelPricing(false))

  it('keeps a name floor and wraps secondary tags instead of squeezing the name', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['anthropic/claude-sonnet-5'],
          name: 'Nous Portal',
          slug: 'nous',
          pricing: {
            'anthropic/claude-sonnet-5': {
              input: '$1.60',
              output: '$8.00',
              cache: '$0.16',
              free: false,
              discount_percent: 20
            }
          }
        }
      ]
    })

    renderMenu()

    const row = (await screen.findByText('Sonnet 5')).closest('[role="menuitem"]')!
    const name = row.querySelector('span.min-w-0.truncate')
    const nameGroup = name?.parentElement
    const price = row.querySelector('[data-slot="model-price"]')

    // One row, two independent columns: the name grows inside its floor while
    // the price/sale/effort column wraps as a unit rather than stealing width.
    expect(name?.className).toContain('min-w-0')
    // The name sizes to its text so the variant tag and row badge stay snug
    // against it; only a genuinely narrow row shrinks it.
    expect(name?.className).not.toContain('flex-1')
    expect(nameGroup?.className).toContain('min-w-28')
    expect(nameGroup?.className).toContain('flex-1')
    expect(price?.parentElement?.className).toContain('flex-wrap')
    expect(price?.parentElement?.contains(name)).toBe(false)
  })

  it('keeps the variant tag snug against the name instead of stranding it at the row edge', async () => {
    renderMenu()

    const row = (await screen.findByText('Gemini 2.5')).closest('[role="menuitem"]')!
    const name = row.querySelector('span.min-w-0.truncate')
    const tag = name?.nextElementSibling as HTMLElement | null

    expect(tag?.textContent).toBe('Flash')
    expect(name?.className).not.toContain('flex-1')
  })

  it('omits the empty trailing column when a row has no rates, badges, or settings', async () => {
    renderMenu()

    const row = (await screen.findByText('Gemini 2.5')).closest('[role="menuitem"]')!

    expect(row.querySelector('.flex-wrap')).toBeNull()
  })
})

describe('row speed chip gating', () => {
  it('never labels a fast-only or -fast variant row as Ultrafast when serviceTier is ultrafast', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          capabilities: {
            'claude-opus-4.8': { fast: true, reasoning: true },
            'claude-sonnet-5': { fast: false, reasoning: true },
            'claude-sonnet-5-fast': { fast: false, reasoning: true }
          },
          models: ['claude-opus-4.8', 'claude-sonnet-5', 'claude-sonnet-5-fast'],
          name: 'Anthropic',
          slug: 'anthropic'
        }
      ]
    })

    renderMenu({ fast: true, model: 'claude-sonnet-5-fast', provider: 'anthropic', serviceTier: 'ultrafast' })

    const variantRow = (await screen.findByText('Sonnet 5')).closest('[role="menuitem"]')!
    expect(variantRow.textContent).toContain('Fast')
    expect(variantRow.textContent).not.toContain('Ultrafast')
    cleanup()

    renderMenu({ fast: true, model: 'claude-opus-4.8', provider: 'anthropic', serviceTier: 'ultrafast' })

    const paramRow = (await screen.findByText('Opus 4.8')).closest('[role="menuitem"]')!
    expect(paramRow.textContent).not.toContain('Ultrafast')
    expect(paramRow.textContent).not.toContain('Fast')
  })
})

// Codex's `<model>-900k` sibling is the same model with the account's larger
// window, not a second model: one row, and a context toggle in its Options that
// swaps the session between the two ids the way a `-fast` variant does.
describe('large-context (-900k) siblings', () => {
  const codex = {
    capabilities: {
      'gpt-6-sol': { fast: true, reasoning: true },
      'gpt-6-sol-900k': { context_window: 872_000, fast: true, reasoning: true }
    },
    models: ['gpt-6-sol', 'gpt-6-sol-900k', 'gpt-6-luna-900k'],
    name: 'OpenAI Codex',
    slug: 'openai-codex'
  }

  const openOptions = async () => {
    const input = await screen.findByRole('textbox', { name: 'Search models' })

    await waitFor(() => expect(rowNames().some(name => /6-sol/i.test(name))).toBe(true))
    fireEvent.keyDown(input, { key: 'ArrowRight' })

    return screen.findByRole('switch', { name: '872K context' })
  }

  const rowNames = () =>
    screen
      .queryAllByRole('menuitem')
      .filter(row => row.dataset.slot === 'dropdown-menu-sub-trigger')
      .map(row => row.textContent ?? '')

  it('collapses X-900k into X and toggles the session onto the large-context id', async () => {
    getGlobalModelOptions.mockResolvedValue({ providers: [codex] })
    const select = renderMenu({ model: 'gpt-6-sol', provider: 'openai-codex' })

    const toggle = await openOptions()

    // X-900k is folded into X; a lone -900k without its base stays a normal row.
    expect(rowNames().filter(name => /6-sol/i.test(name))).toHaveLength(1)
    expect(rowNames().some(name => /6-luna/i.test(name))).toBe(true)
    expect(toggle.getAttribute('aria-checked')).toBe('false')

    fireEvent.click(toggle)

    expect(select).toHaveBeenCalledWith('gpt-6-sol-900k', 'openai-codex')
  })

  it('shows X selected with the toggle on while the session runs X-900k, and toggles back', async () => {
    getGlobalModelOptions.mockResolvedValue({ providers: [codex] })
    const select = renderMenu({ model: 'gpt-6-sol-900k', provider: 'openai-codex' })

    const toggle = await openOptions()
    const row = rowNames().find(name => /6-sol/i.test(name))

    expect(toggle.getAttribute('aria-checked')).toBe('true')
    expect(row).toContain('872K')

    fireEvent.click(toggle)

    expect(select).toHaveBeenCalledWith('gpt-6-sol', 'openai-codex')
  })

  it("offers the active sibling's own declared effort levels, not the base model's", async () => {
    const declared = {
      ...codex,
      capabilities: {
        'gpt-6-sol': { ...codex.capabilities['gpt-6-sol'], reasoning_efforts: ['none', 'low', 'high'] },
        'gpt-6-sol-900k': { ...codex.capabilities['gpt-6-sol-900k'], reasoning_efforts: ['none', 'high'] }
      }
    }

    getGlobalModelOptions.mockResolvedValue({ providers: [declared] })
    renderMenu({ model: 'gpt-6-sol-900k', provider: 'openai-codex' })
    await openOptions()

    expect(screen.getAllByRole('menuitemradio').map(row => row.textContent)).toEqual(['High'])
  })

  it('keeps a family shown when only its -900k row was kept visible before the fold', async () => {
    setVisibleModels(new Set([modelVisibilityKey('openai-codex', 'gpt-6-sol-900k')]))
    getGlobalModelOptions.mockResolvedValue({ providers: [codex] })
    renderMenu()

    await waitFor(() => expect(rowNames().some(name => /6-sol/i.test(name))).toBe(true))
  })

  it('folds a favourite saved on the -900k row onto its base row, where its star clears it', async () => {
    $favoriteModels.set([favoriteModelKey('openai-codex', 'gpt-6-sol-900k')])
    getGlobalModelOptions.mockResolvedValue({ providers: [codex] })
    renderMenu()

    await screen.findByText('Favorites')
    const star = await screen.findByRole('button', { name: 'Remove from favorites' })

    expect(star.closest('[data-slot="dropdown-menu-sub-trigger"]')?.textContent).toMatch(/6-sol/i)

    fireEvent.click(star)

    expect($favoriteModels.get()).toEqual([])
  })
})
