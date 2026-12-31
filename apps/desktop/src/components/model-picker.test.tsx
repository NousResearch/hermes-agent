import type { ModelOptionProvider, ModelOptionsResult, ProviderUsage } from '@hermes/shared'
import { fuzzyRank, modelSearchText } from '@hermes/shared'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $customModels } from '@/store/custom-models'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { localModelsKey, localModelsOwner } from '@/store/local-runtime-jobs'
import { setShowModelPricing } from '@/store/model-pricing'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'
import type { LocalRuntimeJob } from '@/types/hermes'

import { ModelPickerDialog } from './model-picker'

// The jobs query refetches on mount and would replace a seeded cache entry with
// whatever the backend answers; answering with the seeded jobs keeps the two equal.
const seededJobs: { current: readonly LocalRuntimeJob[] } = vi.hoisted(() => ({ current: [] }))

const startManualProviderOAuth = vi.hoisted(() => vi.fn())
vi.mock('@/store/onboarding', () => ({ startManualProviderOAuth }))

vi.mock('@/hermes', () => ({
  getLocalModelsJobs: vi.fn(async () => ({ jobs: [...seededJobs.current] })),
  getLocalModelsStatus: vi.fn().mockResolvedValue({ loading: {} })
}))
vi.mock('@/lib/model-options', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestModelOptions: vi.fn()
}))

import { requestModelOptions } from '@/lib/model-options'

stubResizeObserver()
stubMenuDomApis()

const OPTIONS: ModelOptionsResult = {
  model: 'Qwen3.6-27B-UD-Q4_K_XL',
  provider: 'llamacpp',
  providers: [
    {
      slug: 'llamacpp',
      name: 'Local',
      models: ['Qwen3.6-27B-UD-Q4_K_XL'],
      is_current: true,
      authenticated: true
    },
    {
      slug: 'nous',
      name: 'Nous',
      models: ['Hermes-4.5'],
      authenticated: true
    }
  ]
}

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

// One client per test, created in beforeEach: the tests seed jobs BEFORE
// rendering, so the picker must mount against the client that was seeded.
let client: QueryClient = new QueryClient()

function setRuntimeJobs(jobs: readonly LocalRuntimeJob[]): void {
  // The jobs store keeps jobs in react-query, not an atom: seed the cache
  // directly the way production populates it (localModelsKey(owner, 'jobs')).
  seededJobs.current = jobs
  client.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), jobs)
}

function renderPicker(ui?: Partial<Parameters<typeof ModelPickerDialog>[0]>) {
  const element: ReactElement = (
    <QueryClientProvider client={client}>
      <I18nProvider>
        <ModelPickerDialog
          currentModel="Qwen3.6-27B-UD-Q4_K_XL"
          currentProvider="llamacpp"
          onOpenChange={() => undefined}
          onSelect={() => undefined}
          open
          {...ui}
        />
      </I18nProvider>
    </QueryClientProvider>
  )

  return render(element)
}

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  vi.mocked(requestModelOptions).mockResolvedValue(OPTIONS)
  setRuntimeJobs([])
  // These suites exercise the local-models rows, which ship behind --local.
  $localModelsEnabled.set(true)
  // Prices are opt-in chrome; tests that assert them turn the setting on themselves.
  setShowModelPricing(false)
})

afterEach(() => {
  cleanup()
  setShowModelPricing(false)
  vi.clearAllMocks()
})

it('shows the selected route when the last response used a fallback', async () => {
  vi.mocked(requestModelOptions).mockResolvedValue({
    ...OPTIONS,
    serving_fallback: { model: 'Hermes-4.5', provider: 'nous' }
  })
  renderPicker({ currentModel: 'Hermes-4.5', currentProvider: 'nous', sessionId: 's' })
  expect(await screen.findByText(/Qwen3\.6-27B-UD-Q4_K_XL · llamacpp/)).toBeTruthy()
})

it('offers sign-in for a model-less expired provider on the dialog owner', async () => {
  vi.mocked(requestModelOptions).mockResolvedValue({ providers: [{ name: 'Example', reauth_required: true, slug: 'example' }] })
  const onOpenChange = vi.fn()
  renderPicker({ onOpenChange, ownerConnectionId: 'remote', profile: 'target', setupOwner: { connectionId: 'remote', profile: 'alias' } })
  fireEvent.click(await screen.findByText('Sign in again'))
  expect(onOpenChange).toHaveBeenCalledWith(false)
  expect(startManualProviderOAuth).toHaveBeenCalledWith('example', { connectionId: 'remote', profile: 'alias' })
})

describe('persistent pooled usage in the dialog', () => {
  const row = (usage: ProviderUsage): ModelOptionProvider => ({
    models: ['acme-model-a'],
    name: 'Acme Pooled',
    slug: 'acme-pooled',
    usage: { display_mode: 'persistent', ...usage }
  })

  const portal = () =>
    screen.queryByLabelText('Close', { selector: '[data-model-picker-portal="true"] button' })?.closest<HTMLElement>(
      '[data-model-picker-portal="true"]'
    ) ?? null

  it('keeps the Codex chip, tooltip, rounding and a single request', async () => {
    const windows = [
      { label: 'Session', used_percent: 90.6 },
      { label: 'Weekly', used_percent: 38 }
    ]

    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [{ models: ['gpt-test'], name: 'OpenAI Codex', slug: 'openai-codex', usage: { windows } }]
    })
    renderPicker()
    const chip = await screen.findByText('9% left')
    fireEvent.pointerMove(chip, { pointerType: 'mouse' })
    const tip = await screen.findByRole('tooltip')
    expect(tip.textContent).toContain('Session: 9% left')
    expect(tip.textContent).toContain('Weekly: 62% left')
    expect(requestModelOptions).toHaveBeenCalledTimes(1)
    expect(screen.queryByText(/% remaining/)).toBeNull()
  })

  it('fills in account readings that arrive after the picker opened, then stops asking', async () => {
    const pool = (state: 'limited' | 'unknown'): ModelOptionProvider => ({
      models: ['gpt-test'],
      name: 'OpenAI Codex',
      slug: 'openai-codex',
      usage: {
        accounts: ['one', 'two'].map(label => ({
          id: label,
          label,
          state,
          resets_at: null,
          windows: state === 'limited' ? [{ label: 'Weekly', used_percent: 100 }] : []
        }))
      }
    })

    vi.mocked(requestModelOptions)
      .mockResolvedValueOnce({ providers: [pool('unknown')] })
      .mockResolvedValue({ providers: [pool('limited')] })
    renderPicker()
    expect(await screen.findByText('2 accounts')).toBeTruthy()
    // Every account reads as limited once the reading lands, so the chip itself changes.
    expect(await screen.findByText('Limited', undefined, { timeout: 10_000 })).toBeTruthy()
    expect(requestModelOptions).toHaveBeenCalledTimes(2)
    await new Promise(resolve => setTimeout(resolve, 3_500))
    expect(requestModelOptions).toHaveBeenCalledTimes(2)
  }, 15_000)

  it('fills in a single login whose first reading was still pending', async () => {
    const single: ModelOptionProvider = { models: ['gpt-test'], name: 'OpenAI Codex', slug: 'openai-codex' }

    vi.mocked(requestModelOptions)
      .mockResolvedValueOnce({ providers: [{ ...single, usage_pending: true }] })
      .mockResolvedValue({ providers: [{ ...single, usage: { windows: [{ label: 'Weekly', used_percent: 8 }] } }] })
    renderPicker()
    expect(await screen.findByText('92% left', undefined, { timeout: 10_000 })).toBeTruthy()
  }, 15_000)

  it('fetches on-demand usage once, merges it by slug and never selects from the popover', async () => {
    const onSelect = vi.fn()

    vi.mocked(requestModelOptions).mockImplementation(async opts =>
      opts.pickerUsage
        ? {
            providers: [
              row({
                model_shares: [{ model_id: 'acme-model-a', percent: 100 }],
                on_demand: true,
                windows: [{ label: 'Pooled', resets_at: '2099-01-01T08:00:00Z', used_percent: 99.9 }]
              })
            ]
          }
        : { providers: [row({ on_demand: true }), OPTIONS.providers[0]] }
    )
    renderPicker({ onSelect })
    const button = await screen.findByRole('button', { name: '0.1% remaining' })
    fireEvent.pointerEnter(button, { pointerType: 'mouse' })
    expect(await screen.findByText('99.9% used')).toBeTruthy()
    const popover = portal()!
    expect(popover.className).toContain('pointer-events-auto')
    fireEvent.click(popover)
    fireEvent.click(button)
    fireEvent.keyDown(button, { key: 'Enter' })
    fireEvent.click(within(popover).getByLabelText('Close'))
    expect(onSelect).not.toHaveBeenCalled()
    expect(vi.mocked(requestModelOptions).mock.calls.filter(([opts]) => opts.pickerUsage)).toHaveLength(1)
  })

  it.each([
    [0, 1, '100.0% remaining', 'text-ds-success'],
    [69.9, 1, '30.1% remaining', 'text-ds-success'],
    [70, 1, '30.0% remaining', 'text-ds-warning'],
    [89.9, 0, '10% remaining', 'text-ds-warning'],
    [90, 0, '10% remaining', 'text-ds-danger'],
    [100, 1, '0.0% remaining', 'text-ds-danger']
  ] as const)('uses the declared thresholds and precision at %s%% used', async (used_percent, precision, label, tone) => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        row({
          danger_used_percent: 90,
          model_shares: [{ model_id: 'acme-model-a', percent: 100 }],
          precision,
          warn_used_percent: 70,
          windows: [{ label: 'Pooled', used_percent }]
        })
      ]
    })
    renderPicker()
    const chip = await screen.findByText(label)
    expect(chip.classList.contains(tone)).toBe(true)
    fireEvent.click(chip)
    await waitFor(() => expect(portal()).toBeTruthy())
    // Zero used: no share breakdown (there is nothing to divide).
    expect(Boolean(within(portal()!).queryByText('Share of usage by model'))).toBe(used_percent > 0)
  })

  it('hides an unavailable allowance when the policy says so, shows it otherwise', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({ providers: [row({ show_unavailable: false, unavailable: true })] })
    const { unmount } = renderPicker()
    expect(await screen.findByText('acme-pooled · 1')).toBeTruthy()
    expect(screen.queryByText('Usage temporarily unavailable')).toBeNull()
    unmount()
    vi.mocked(requestModelOptions).mockResolvedValue({ providers: [row({ unavailable: true })] })
    renderPicker()
    expect(await screen.findByText('Usage temporarily unavailable')).toBeTruthy()
    expect(screen.queryByText(/% remaining/)).toBeNull()
  })

  it('never sends picker_usage when no row asks for on-demand usage', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [row({ windows: [{ label: 'Pooled', used_percent: 10 }] })]
    })
    renderPicker()
    expect(await screen.findByText('90.0% remaining')).toBeTruthy()
    expect(requestModelOptions).toHaveBeenCalledTimes(1)
  })
})

describe('confirmed custom model selection', () => {
  const slug = 'claude-opus-5-5'
  const storageKey = 'hermes.desktop.custom-models'

  beforeEach(() => {
    $customModels.set([])
    localStorage.removeItem(storageKey)
    vi.mocked(requestModelOptions).mockResolvedValue({
      model: 'deepseek/v4',
      provider: 'nous',
      providers: [
        { slug: 'nous', name: 'Nous', models: ['deepseek/v4'] },
        { slug: 'anthropic', name: 'Anthropic', models: ['claude-sonnet-5-5'] }
      ]
    })
  })

  afterEach(() => {
    $customModels.set([])
    localStorage.removeItem(storageKey)
  })

  async function offerCustom() {
    fireEvent.click(await screen.findByRole('button', { name: 'Add custom model…' }))
    fireEvent.change(screen.getByPlaceholderText(/Type a model id/), { target: { value: slug } })
    return screen.findAllByRole('option', { name: new RegExp(slug) })
  }

  it.each([null, { model: 'anthropic/claude-opus-5.5', provider: 'nous' }])(
    'waits for a deferred custom pick to commit (%j)',
    async route => {
      const { promise: committed, resolve } = Promise.withResolvers<{ model: string; provider: string } | null>()
      const onSelect = vi.fn(async () => ({ accepted: true, committed }))
      const onOpenChange = vi.fn()
      renderPicker({ onOpenChange, onSelect })

      const options = await offerCustom()
      fireEvent.click(options.find(option => option.textContent?.endsWith('Nous'))!)
      await waitFor(() => expect(onOpenChange).toHaveBeenCalledWith(false))
      expect(onSelect).toHaveBeenCalledWith({ model: slug, provider: 'nous' })
      const storedWhileQueued = localStorage.getItem(storageKey)

      await act(async () => resolve(route))

      expect(storedWhileQueued).toBeNull()
      expect($customModels.get()).toEqual(route ? [route] : [])
    }
  )

  it.each([null, { model: 'anthropic/claude-opus-5.5', provider: 'nous' }])(
    'remembers a guarded custom pick only after its confirmation settles (%j)',
    async route => {
      const { promise, resolve } = Promise.withResolvers<typeof route>()
      const consumeConfirmCommit = vi.fn(() => promise)
      const onSelect = vi.fn(async () => false)
      renderPicker({ consumeConfirmCommit, onSelect })

      const options = await offerCustom()
      fireEvent.click(options.find(option => option.textContent?.endsWith('Nous'))!)
      await waitFor(() => expect(consumeConfirmCommit).toHaveBeenCalledWith({
        model: slug, provider: 'nous'
      }))
      expect(onSelect).toHaveBeenCalledWith({ model: slug, provider: 'nous' })
      expect(localStorage.getItem(storageKey)).toBeNull()

      await act(async () => resolve(route))
      expect($customModels.get()).toEqual(route ? [route] : [])
    }
  )

  it('skips expired Anthropic for a bare Claude ID and keeps sign-in separate from selection', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({ providers: [
      { slug: 'nous', name: 'Nous', models: ['deepseek/v4'] },
      { slug: 'anthropic', name: 'Anthropic', models: [slug], reauth_required: true }
    ] })
    const onSelect = vi.fn()
    renderPicker({ onSelect })
    const options = await offerCustom()
    expect(options.map(option => option.textContent)).toEqual([`Use “${slug}” as a custom model on Nous`])
    fireEvent.click(screen.getByText('Sign in again'))
    expect(startManualProviderOAuth).toHaveBeenCalledWith('anthropic', 'default')
    expect(onSelect).not.toHaveBeenCalled()
    expect(localStorage.getItem(storageKey)).toBeNull()
  })

  it('offers the native Anthropic row first for a bare Claude ID', async () => {
    renderPicker({ currentModel: 'deepseek/v4', currentProvider: 'nous' })

    expect((await offerCustom()).map(option => option.textContent)).toEqual([
      `Use “${slug}” as a custom model on Anthropic`,
      `Use “${slug}” as a custom model on Nous`
    ])
  })

  it.each([true, false, new Error('400: unknown model')])(
    'only remembers the custom ID when the selection succeeds (%s)',
    async outcome => {
      const pending = Promise.withResolvers<boolean>()
      const onSelect = vi.fn(() => pending.promise)
      const onOpenChange = vi.fn()
      renderPicker({ onOpenChange, onSelect })

      const options = await offerCustom()
      fireEvent.click(options.find(option => option.textContent?.endsWith('Nous'))!)
      expect(onSelect).toHaveBeenCalledWith({ model: slug, provider: 'nous' })
      const storedBeforeAnswer = localStorage.getItem(storageKey)

      if (outcome instanceof Error) {
        pending.reject(outcome)
      } else {
        pending.resolve(outcome)
      }

      if (outcome === true) {
        await waitFor(() => expect(localStorage.getItem(storageKey)).toContain(slug))
        expect(onOpenChange).toHaveBeenCalledWith(false)
      } else {
        await pending.promise.catch(() => undefined)
        expect(localStorage.getItem(storageKey)).toBeNull()
        expect(onOpenChange).not.toHaveBeenCalled()
      }

      expect(storedBeforeAnswer).toBeNull()
    }
  )
})

describe('ModelPickerDialog download rows', () => {
  it('shows an in-flight download as a disabled progress row in the Local group', async () => {
    setRuntimeJobs([DOWNLOAD_JOB])
    renderPicker()

    expect(await screen.findByText('Qwen3.6-27B-UD-Q4_K_XL')).toBeTruthy()

    const row = screen.getByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')

    expect(row).toBeTruthy()
    expect(screen.getByText('41%')).toBeTruthy()

    // Disabled: cmdk marks the item unselectable.
    const item = row.closest('[cmdk-item]')

    expect(item?.getAttribute('aria-disabled')).toBe('true')
  })

  it('shows a first-ever download under its own Local group when no local provider exists yet', async () => {
    setRuntimeJobs([DOWNLOAD_JOB])
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [OPTIONS.providers![1]]
    })
    renderPicker()

    expect(await screen.findByText('Hermes-4.5')).toBeTruthy()
    expect(screen.getByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')).toBeTruthy()
    expect(screen.getByText('41%')).toBeTruthy()
  })

  it('quickstart shows while downloading but not during later phases', async () => {
    const quickstart: LocalRuntimeJob = { ...DOWNLOAD_JOB, job_id: 'q1', kind: 'quickstart', phase: 'downloading' }

    setRuntimeJobs([quickstart])
    renderPicker()
    expect(await screen.findByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')).toBeTruthy()

    // The model is staged once quickstart moves on to activating it — the
    // placeholder row must leave rather than sit beside the real model.
    setRuntimeJobs([{ ...quickstart, phase: 'starting-server' }])
    await waitFor(() => {
      expect(screen.queryByText('Qwen3.8 Flash Next (UD-Q4_K_XL)')).toBeNull()
    })
  })

  it('refetches the model options when a download it saw running completes', async () => {
    setRuntimeJobs([DOWNLOAD_JOB])
    renderPicker()
    await screen.findByText('Qwen3.6-27B-UD-Q4_K_XL')

    expect(vi.mocked(requestModelOptions).mock.calls.length).toBe(1)

    setRuntimeJobs([{ ...DOWNLOAD_JOB, status: 'done', phase: 'done' }])
    await waitFor(() => {
      expect(vi.mocked(requestModelOptions).mock.calls.length).toBe(2)
    })
  })
})

const WINDOW_USAGE = {
  kind: 'usage_window' as const,
  plan: 'Window Plan',
  gauges: [
    { label: 'day', left_fraction: 0.82, scope: 'all', style: 'green' },
    { label: 'week', left_fraction: 0.97, scope: 'all', style: 'green' }
  ]
}

// The gateway's multipliers and basis, passed through by the backend (Hermes never computes them).
const WINDOW_CHIPS = {
  usage_basis: 'example/model-d',
  usage_basis_name: 'Model D',
  usage_free_models: ['example/model-free:free'],
  usage_multipliers: { 'example/model-b': 15, 'example/model-d': 1 }
}

// What an older backend sent for a credit-grant subscription; the picker no longer draws it.
const CREDIT_GRANT_USAGE = {
  kind: 'subscription_cap',
  plan: 'Credit Plan',
  gauges: [{ label: 'credits', left_fraction: 0.62, style: 'green' }]
}

describe('ModelPickerDialog plan usage', () => {
  it('shows the multiplier chips, the basis line and no prices on a usage-window plan', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d', 'example/model-b', 'example/model-free:free'],
          authenticated: true,
          plan_usage: WINDOW_USAGE,
          ...WINDOW_CHIPS
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    expect(await screen.findByText('Every model below is included', { exact: false })).toBeTruthy()
    // Gauges read as used and fill up: 0.82 left → 18% used, 0.97 left → 3% used.
    expect(screen.getByText('18% used')).toBeTruthy()
    expect(screen.getByText('3% used')).toBeTruthy()
    // The gateway's multiplier replaces the old word; Free keeps its chip; one line names the basis.
    expect(screen.getByText('Free')).toBeTruthy()
    expect(screen.getByText('15×')).toBeTruthy()
    expect(screen.getByText('1×')).toBeTruthy()
    expect(screen.getByText('15×').getAttribute('title')).toBe(
      "Uses about 15× as much of your plan's usage per request as Model D."
    )
    expect(screen.getByText('1× = Model D price')).toBeTruthy()
    expect(screen.queryByText('Large')).toBeNull()
    expect(screen.queryByText(/large-model limit/)).toBeNull()
    expect(screen.getByText('Window Plan')).toBeTruthy()
    expect(screen.queryByText('★')).toBeNull()
    // No featured picks in the plan: one flat list, no section titles.
    expect(screen.queryByText('Recommended')).toBeNull()
    expect(screen.queryByText(/\$1\.00/)).toBeNull()
    expect(screen.queryByText(/Input \/ Output/)).toBeNull()
    // An older backend sends no month gauge: no month row.
    expect(screen.queryByText('Month')).toBeNull()
  })

  it('shows a month row when the plan sends one', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d'],
          authenticated: true,
          plan_usage: {
            ...WINDOW_USAGE,
            gauges: [...WINDOW_USAGE.gauges, { label: 'month', left_fraction: 0.6, scope: 'all', style: 'green' }]
          },
          ...WINDOW_CHIPS
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    expect(await screen.findByText('Month')).toBeTruthy()
    expect(screen.getByText('40% used')).toBeTruthy()
  })

  it('draws a gauge the client has no words for with the server title', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d'],
          authenticated: true,
          plan_usage: {
            ...WINDOW_USAGE,
            gauges: [
              { label: 'five_hour', left_fraction: 0.5, scope: 'all', style: 'yellow', title: 'Next 5 hours' },
              ...WINDOW_USAGE.gauges
            ]
          },
          ...WINDOW_CHIPS
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    expect(await screen.findByText('Next 5 hours')).toBeTruthy()
    expect(screen.getByText('50% used')).toBeTruthy()
  })

  it('a spent top-tier allowance dims no row', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d', 'example/model-b', 'example/model-free:free'],
          authenticated: true,
          plan_usage: {
            ...WINDOW_USAGE,
            gauges: [
              { label: 'day', left_fraction: 0.5, scope: 'all', style: 'green' },
              { label: 'top_tier', left_fraction: 0, scope: 'top_tier', style: 'red' }
            ]
          },
          ...WINDOW_CHIPS
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    // A top-tier allowance dims nothing.
    const pricey = await screen.findByText('example/model-b')
    expect(pricey.closest('span')?.className).not.toContain('text-muted-foreground')
    expect(screen.getByText('example/model-free:free').closest('span')?.className).not.toContain(
      'text-muted-foreground'
    )
    expect(screen.queryByText('used up', { exact: false })).toBeNull()
  })

  it('a spent day is one line above the list, not a note on every paid row', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d', 'example/model-b', 'example/model-free:free'],
          authenticated: true,
          plan_usage: {
            ...WINDOW_USAGE,
            gauges: [{ label: 'day', left_fraction: 0, scope: 'all', style: 'red' }]
          },
          ...WINDOW_CHIPS
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    // A spent all-model allowance is said once, above the list, not on every paid row.
    expect(await screen.findByText('Daily limit reached', { exact: false })).toBeTruthy()
    expect(screen.queryByText('used up')).toBeNull()
    // Paid rows dim; the free row never does.
    expect(screen.getByText('example/model-b').closest('span')?.className).toContain('text-muted-foreground')
    expect(screen.getByText('example/model-free:free').closest('span')?.className).not.toContain(
      'text-muted-foreground'
    )
  })

  it('says paid models now use credits (pay as you go) when top-up credits will pay', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d', 'example/model-b', 'example/model-free:free'],
          authenticated: true,
          plan_usage: {
            ...WINDOW_USAGE,
            credits_pay: true,
            gauges: [{ label: 'week', left_fraction: 0, scope: 'all', style: 'red' }]
          },
          ...WINDOW_CHIPS
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    expect(await screen.findByText('Weekly limit reached', { exact: false })).toBeTruthy()
    expect(screen.getByText('· paid models now use your credits (pay as you go)', { exact: false })).toBeTruthy()
    expect(screen.queryByText('used up')).toBeNull()
    expect(screen.queryByText('uses credits')).toBeNull()
  })

  it('words a spent top-tier allowance once in the limit line when credits pay', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d', 'example/model-b', 'example/model-free:free'],
          authenticated: true,
          plan_usage: {
            ...WINDOW_USAGE,
            credits_pay: true,
            gauges: [
              { label: 'day', left_fraction: 0.5, scope: 'all', style: 'green' },
              { label: 'top_tier', left_fraction: 0, scope: 'top_tier', style: 'red' }
            ]
          },
          ...WINDOW_CHIPS
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    expect(
      await screen.findByText('· Large models now use your credits (pay as you go)', { exact: false })
    ).toBeTruthy()
    expect(screen.queryByText('uses credits')).toBeNull()
    expect(screen.queryByText('used up', { exact: false })).toBeNull()
  })

  it('keeps prices and shows no plan chrome for a credit-grant subscription', async () => {
    setShowModelPricing(true)
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d'],
          authenticated: true,
          pricing: {
            'example/model-d': { input: '$1.00', output: '$5.00', free: false }
          },
          plan_usage: CREDIT_GRANT_USAGE
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    expect(await screen.findByText('$1.00 / $5.00')).toBeTruthy()
    expect(screen.queryByText('Credit Plan', { exact: false })).toBeNull()
    expect(screen.queryByText(/% used/)).toBeNull()
  })

  it('splits Recommended from Other models on a usage-window plan, flat while searching', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-b', 'example/model-d', 'example/model-free:free'],
          authenticated: true,
          plan_usage: { ...WINDOW_USAGE, featured_model_ids: ['example/model-b'] },
          ...WINDOW_CHIPS
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    expect(await screen.findByText('Recommended')).toBeTruthy()
    expect(screen.getByText('Other models')).toBeTruthy()
  })

  it('shows no sections or usage chips for a credit-grant account', async () => {
    setShowModelPricing(true)
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d'],
          authenticated: true,
          pricing: { 'example/model-d': { input: '$1.00', output: '$5.00', free: false } },
          plan_usage: { ...CREDIT_GRANT_USAGE, featured_model_ids: ['example/model-d'] },
          usage_basis: 'example/model-d',
          usage_multipliers: { 'example/model-d': 1 }
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    expect(await screen.findByText('$1.00 / $5.00')).toBeTruthy()
    expect(screen.queryByText('Recommended')).toBeNull()
    expect(screen.queryByText('1×')).toBeNull()
    expect(screen.queryByText(/1× =/)).toBeNull()
  })

  it('shows only Free for a usage_levels payload', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-b', 'example/model-free:free'],
          authenticated: true,
          plan_usage: WINDOW_USAGE,
          usage_free_models: ['example/model-free:free'],
          usage_levels: { 'example/model-b': 'top_tier', 'example/model-free:free': 'free' }
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-b', currentProvider: 'nous' })

    expect(await screen.findByText('Free')).toBeTruthy()
    expect(screen.queryByText('Large')).toBeNull()
    expect(screen.queryByText(/×/)).toBeNull()
  })

  it('names the basis with the gateway name even when that model is not listed', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-a'],
          authenticated: true,
          plan_usage: WINDOW_USAGE,
          usage_basis: 'example/model-d',
          usage_basis_name: 'Gateway Model D',
          usage_multipliers: { 'example/model-a': 0.05 }
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-a', currentProvider: 'nous' })

    const chip = await screen.findByText('<0.1×')
    expect(chip.getAttribute('title')).toBe("Uses less of your plan's usage per request than Gateway Model D.")
    expect(screen.getByText('1× = Gateway Model D price')).toBeTruthy()
  })

  it('shows decimals under 1 and tones pricier multipliers amber, then red', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-a', 'example/model-b', 'example/model-c', 'example/model-d'],
          authenticated: true,
          plan_usage: WINDOW_USAGE,
          usage_basis: 'example/model-x',
          usage_basis_name: 'Gateway Model X',
          usage_multipliers: {
            'example/model-a': 0.4,
            'example/model-b': 10,
            'example/model-c': 20,
            'example/model-d': 55
          }
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-z', currentProvider: 'nous' })

    const tone = (text: string) => screen.getByText(text).getAttribute('data-usage-tone')
    const cheap = await screen.findByText('0.4×')
    expect(cheap.getAttribute('title')).toBe(
      "Uses about 0.4× as much of your plan's usage per request as Gateway Model X."
    )
    expect([tone('0.4×'), tone('10×'), tone('20×'), tone('55×')]).toEqual(['low', 'low', 'mid', 'high'])
  })

  it('shows per-Mtok prices beside the multiplier only when the pricing setting is on', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'nous',
          name: 'Nous',
          models: ['example/model-d', 'example/model-b', 'example/model-free:free'],
          authenticated: true,
          plan_usage: WINDOW_USAGE,
          ...WINDOW_CHIPS,
          pricing: {
            'example/model-b': { input: '$3.00', output: '$15.00', free: false },
            'example/model-d': { input: '$1.00', output: '$5.00', free: false },
            'example/model-free:free': { input: 'Free', output: 'Free', free: true }
          }
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'nous' })

    // Off (the default): the plan's multiplier/Free chips own the row and no prices paint.
    expect(await screen.findByText('15×')).toBeTruthy()
    expect(screen.queryByText('$1.00 / $5.00')).toBeNull()

    act(() => setShowModelPricing(true))

    expect(await screen.findByText('$1.00 / $5.00')).toBeTruthy()
    expect(screen.getByText('$3.00 / $15.00')).toBeTruthy()
    // The multipliers stay beside the prices.
    expect(screen.getByText('15×')).toBeTruthy()
    expect(screen.getByText('1×')).toBeTruthy()
    // A free row is labelled once, by the multiplier chip — the price column does not repeat it.
    expect(screen.getAllByText('Free')).toHaveLength(1)
  })
})

describe('ModelPickerDialog model pricing setting', () => {
  it('shows $/Mtok prices on a standard provider once the pricing setting is on', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [
        {
          slug: 'openrouter',
          name: 'OpenRouter',
          models: ['example/model-d'],
          authenticated: true,
          pricing: { 'example/model-d': { input: '$1.00', output: '$5.00', free: false } }
        }
      ]
    })
    renderPicker({ currentModel: 'example/model-d', currentProvider: 'openrouter' })

    await screen.findByText('example/model-d')
    expect(screen.queryByText('$1.00 / $5.00')).toBeNull()

    act(() => setShowModelPricing(true))

    expect(await screen.findByText('$1.00 / $5.00')).toBeTruthy()
  })
})

describe('ModelPickerDialog search ranking', () => {
  // Rows must come out in the order the shared fuzzyRank produces — the same
  // helper the web and TUI pickers use — so a query ranks identically on
  // every surface. Curated order puts the scattered match first; the ranked
  // order does not, which is what proves the picker is not substring-filtering.
  const MODELS = ['glm-4.6-omni', 'claude-sonnet-4', 'gpt-4o']

  it('orders model rows exactly as the shared fuzzyRank does', async () => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [{ slug: 'nous', name: 'Nous', models: MODELS, authenticated: true }]
    })
    renderPicker({ currentModel: 'gpt-4o', currentProvider: 'nous' })
    await screen.findByText('gpt-4o')

    const query = 'g4o'
    fireEvent.change(screen.getByRole('combobox'), { target: { value: query } })

    const expected = fuzzyRank(MODELS, query, modelSearchText).map(r => r.item)

    expect(expected).not.toEqual(MODELS.filter(m => expected.includes(m)))
    await waitFor(() => {
      const rows = screen.getAllByRole('option').map(el => el.textContent?.trim())

      expect(rows).toEqual(expected)
    })
  })

  // The ranker took each query letter at its first occurrence, so `opus` and
  // `opus55` were scattered over `anthropic`/`claude` and Sonnet came first.
  it.each(['opus', 'opus55'])('puts the model named by %s first', async query => {
    const catalog = ['qwen/qwen3-coder-plus', 'cohere/command-a-plus', 'anthropic/claude-sonnet-5.5', 'anthropic/claude-opus-5.5']

    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [{ slug: 'openrouter', name: 'OpenRouter', models: catalog, authenticated: true }]
    })
    renderPicker({ currentModel: 'qwen/qwen3-coder-plus', currentProvider: 'openrouter' })
    await screen.findByText('qwen/qwen3-coder-plus')

    fireEvent.change(screen.getByRole('combobox'), { target: { value: query } })

    await waitFor(() => {
      expect(screen.getAllByRole('option')[0]?.textContent?.trim()).toBe('anthropic/claude-opus-5.5')
    })
  })

  // Regression guard: main folded `[-_.]` on both sides (foldIncludes); the
  // shared ranker must too, or a query typed with the "wrong" separator
  // drops every row while the highlighter (which still folds) disagrees.
  it.each([
    ['gpt.4o', 'gpt-4o'],
    ['claude_3', 'claude-3-opus'],
    ['qwen3-8', 'qwen3.8-flash']
  ])('separator variant %s still lists %s', async (query, expected) => {
    const catalog = ['gpt-4o', 'claude-3-opus', 'qwen3.8-flash']

    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [{ slug: 'nous', name: 'Nous', models: catalog, authenticated: true }]
    })
    renderPicker({ currentModel: 'gpt-4o', currentProvider: 'nous' })
    await screen.findByText('gpt-4o')

    fireEvent.change(screen.getByRole('combobox'), { target: { value: query } })

    await waitFor(() => {
      const rows = screen.getAllByRole('option').map(el => el.textContent?.trim())

      expect(rows).toContain(expected)
    })
  })
})

describe('Enter with no query', () => {
  // The provider order changed (Nous first, then alphabetical); Enter must still keep the
  // current model instead of committing whichever row the new order put on top.
  it.each([
    ['without Nous', []],
    ['with Nous connected', [{ slug: 'nous', name: 'Nous Portal', models: ['hermes-test'], authenticated: true }]]
  ])('keeps the current model %s', async (_label, extra) => {
    vi.mocked(requestModelOptions).mockResolvedValue({
      model: 'gemini-test',
      provider: 'google',
      providers: [
        { slug: 'google', name: 'Google', models: ['gemini-test'], is_current: true, authenticated: true },
        { slug: 'anthropic', name: 'Anthropic', models: ['claude-test'], authenticated: true },
        ...extra
      ]
    })
    const onSelect = vi.fn()
    renderPicker({ currentModel: 'gemini-test', currentProvider: 'google', onSelect })

    await screen.findByText('claude-test')
    fireEvent.keyDown(screen.getByRole('combobox'), { key: 'Enter' })

    await waitFor(() => expect(onSelect).toHaveBeenCalled())
    expect(onSelect.mock.calls[0][0]).toMatchObject({ model: 'gemini-test', provider: 'google' })
  })
})

describe('opening on a long catalog', () => {
  it('centers the highlighted model in the list once, after the list arrives', async () => {
    const catalog = Array.from({ length: 40 }, (_, i) => `model-${i}`)

    // jsdom has no layout: the current row sits at 900 (20 tall), everything else at the top (400 tall).
    const layout = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const current = this.getAttribute('role') === 'option' && this.textContent === 'model-33'

      return new DOMRect(0, current ? 900 : 0, 100, current ? 20 : 400)
    })

    vi.mocked(requestModelOptions).mockResolvedValue({
      providers: [{ slug: 'openrouter', name: 'OpenRouter', models: catalog, authenticated: true }]
    })
    renderPicker({ currentModel: 'model-33', currentProvider: 'openrouter' })

    const current = await screen.findByRole('option', { name: /model-33/ })
    const list = current.closest<HTMLElement>('[data-slot="command-list"]')!

    expect(current.getAttribute('aria-selected')).toBe('true')
    expect(list.scrollTop).toBe(710)

    // Searching re-renders the rows; the user's own scroll position is not taken over again.
    list.scrollTop = 5
    fireEvent.change(screen.getByRole('combobox'), { target: { value: 'model-3' } })
    await waitFor(() => expect(screen.queryByRole('option', { name: /model-12/ })).toBeNull())
    expect(list.scrollTop).toBe(5)
    layout.mockRestore()
  })
})
