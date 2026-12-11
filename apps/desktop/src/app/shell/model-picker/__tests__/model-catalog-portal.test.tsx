vi.mock('@/store/profile', async (): Promise<object> => {
  const { atom } = await import('nanostores')

  return { $activeGatewayProfile: atom<string>('default') }
})
vi.mock('@/store/session', async (): Promise<object> => {
  const { atom } = await import('nanostores')

  return { $connection: atom(null), $defaultReasoningEffort: atom<string>('') }
})

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { queryClient } from '@/lib/query-client'
import { $favoriteModels, toggleFavoriteModel } from '@/store/favorite-models'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { localModelsKey, localModelsOwner } from '@/store/local-runtime-jobs'
import { $visibleModels } from '@/store/model-visibility'
import { $shellChoice } from '@/store/shell-variant'
import type { LocalRuntimeJob } from '@/types/hermes'

import { ModelCatalogMenu, ModelMenuCloseContext, type ModelMenuController } from '../../model-catalog-menu'
import { resetRecentModels } from '../filter-state'
import { resetWebTelemetry, setWebTelemetryConsent, setWebTelemetrySink, type WebTelemetryEvent } from '../telemetry'

beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const getGlobalModelOptions = vi.fn()
const closeMenu = vi.fn()

vi.mock('@/hermes', () => ({
  getGlobalModelOptions: (...args: unknown[]) => getGlobalModelOptions(...args),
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

beforeEach(() => {
  queryClient.clear()
  queryClient.setDefaultOptions({ queries: { ...queryClient.getDefaultOptions().queries, retry: false } })
  window.localStorage.clear()
  $visibleModels.set(null)
  $favoriteModels.set([])
  $localModelsEnabled.set(false)
  $shellChoice.set(true)
  resetRecentModels()
  queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [])
  getGlobalModelOptions.mockResolvedValue({
    providers: [
      { models: ['gemini-3.1-pro', 'gemini-2.5-flash'], name: 'Google', slug: 'google' },
      { models: ['openai/gpt-6'], name: 'OpenRouter', slug: 'openrouter' }
    ]
  })
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  queryClient.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [])
  $favoriteModels.set([])
  $shellChoice.set(null)
  resetRecentModels()
  resetWebTelemetry()
  delete window.document.documentElement.dataset.hermesDesktopHost
  vi.clearAllMocks()
})

function renderMenu() {
  const select = vi.fn()
  const onOpenChange = vi.fn()
  const controller: ModelMenuController = {
    applyPreset: vi.fn(),
    current: { effort: '', fast: false, model: 'gemini-3.1-pro', provider: 'google' },
    presetFor: () => ({}),
    select,
    setOptions: vi.fn()
  }

  render(
    <QueryClientProvider client={queryClient}>
      <ModelMenuCloseContext.Provider value={closeMenu}>
        <DropdownMenu modal={false} onOpenChange={onOpenChange} open>
          <DropdownMenuContent>
            <ModelCatalogMenu controller={controller} />
          </DropdownMenuContent>
        </DropdownMenu>
      </ModelMenuCloseContext.Provider>
    </QueryClientProvider>
  )

  return { onOpenChange, select }
}

describe('the portal picker filters the displayed catalog', () => {
  it('narrows to the selected provider without selecting a model or closing the picker', async () => {
    const { onOpenChange, select } = renderMenu()

    await screen.findByText('Gemini 3.1 Pro')
    onOpenChange.mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'All providers' }))
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'OpenRouter' }))

    await waitFor(() => {
      expect(screen.queryByText('Gemini 3.1 Pro')).toBeNull()
      expect(screen.getByText(/gpt/i)).toBeTruthy()
    })

    expect(select).not.toHaveBeenCalled()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
    // The filter controls remain usable: the picker itself never closed.
    expect(screen.getByRole('button', { name: 'Filter' })).toBeTruthy()
  })

  it('shows only favorites when Favorites only is checked, then clears the applied state at Alphabetical', async () => {
    toggleFavoriteModel('google', 'gemini-2.5-flash')

    const { select } = renderMenu()

    await screen.findByText('Favorites')
    const filter = screen.getByRole('button', { name: 'Filter' })

    fireEvent.click(filter)
    fireEvent.click(screen.getByRole('checkbox', { name: 'Favorites only' }))

    await waitFor(() => {
      expect(screen.getByText('Gemini 2.5')).toBeTruthy()
      expect(screen.queryByText('Gemini 3.1 Pro')).toBeNull()
      expect(screen.queryByText('GPT 6')).toBeNull()
    })

    expect(filter.getAttribute('data-applied')).toBe('true')

    fireEvent.click(screen.getByRole('checkbox', { name: 'Favorites only' }))
    fireEvent.click(screen.getByRole('radio', { name: 'Alphabetical order' }))

    expect(filter.getAttribute('data-applied')).toBe('false')
    expect(select).not.toHaveBeenCalled()
  })

  it('portals the Filter menu and closes only it on Escape, never the parent picker', async () => {
    const { onOpenChange, select } = renderMenu()

    await screen.findByText('Gemini 3.1 Pro')
    onOpenChange.mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))

    const menu = screen.getByRole('dialog', { name: 'Filter models' })

    expect(menu.closest('[data-model-picker-portal="true"]')).toBeTruthy()

    fireEvent.keyDown(menu, { key: 'Escape' })

    expect(screen.queryByRole('dialog', { name: 'Filter models' })).toBeNull()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
    expect(screen.getByRole('button', { name: 'Filter' })).toBeTruthy()
    expect(select).not.toHaveBeenCalled()
  })

  it('does not dismiss the picker when interacting inside the portalled Filter menu', async () => {
    const { onOpenChange } = renderMenu()

    await screen.findByText('Gemini 3.1 Pro')
    onOpenChange.mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))

    const checkbox = screen.getByRole('checkbox', { name: 'Favorites only' })

    fireEvent.pointerDown(checkbox)
    fireEvent.click(checkbox)

    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
  })

  it('keeps the picker open when a portalled provider menu is used', async () => {
    const { onOpenChange } = renderMenu()

    await screen.findByText('Gemini 3.1 Pro')
    onOpenChange.mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'All providers' }))
    fireEvent.pointerDown(screen.getByRole('menuitemradio', { name: 'OpenRouter' }))

    expect(screen.getByRole('menu', { name: 'Choose a provider' })).toBeTruthy()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
  })

  it('gives an open benchmark help precedence over the Filter menu for Escape', async () => {
    const { onOpenChange } = renderMenu()

    await screen.findByText('Gemini 3.1 Pro')
    onOpenChange.mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))
    fireEvent.focus(screen.getByRole('button', { name: 'About task rankings' }))

    const help = screen.getByRole('dialog', { name: 'About task rankings' })

    fireEvent.keyDown(help, { key: 'Escape' })

    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()
    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)

    fireEvent.keyDown(screen.getByRole('dialog', { name: 'Filter models' }), { key: 'Escape' })

    expect(screen.queryByRole('dialog', { name: 'Filter models' })).toBeNull()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
  })

  it('keeps the picker open when focus enters the portalled benchmark help', async () => {
    const { onOpenChange } = renderMenu()

    await screen.findByText('Gemini 3.1 Pro')
    onOpenChange.mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))
    fireEvent.focus(screen.getByRole('button', { name: 'About task rankings' }))

    const link = screen.getByRole('link', { name: 'View Hermes Bench (opens in a new tab)' })

    link.focus()

    await waitFor(() => expect(link.ownerDocument.activeElement).toBe(link))
    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
  })

  it('keeps Filter open and tracks the bench link from inside portalled help', async () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    resetWebTelemetry()
    const events: WebTelemetryEvent[] = []

    setWebTelemetrySink(event => events.push(event))
    setWebTelemetryConsent(true)

    renderMenu()

    await screen.findByText('Gemini 3.1 Pro')

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))
    fireEvent.focus(screen.getByRole('button', { name: 'About task rankings' }))

    const link = screen.getByRole('link', { name: 'View Hermes Bench (opens in a new tab)' })

    fireEvent.pointerDown(link)
    fireEvent.click(link)

    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()

    const bench = events.find(
      event => event.name === 'model_picker_control_activated' && event.control === 'bench_link'
    )

    expect(bench?.name).toBe('model_picker_control_activated')
    expect(bench?.name === 'model_picker_control_activated' ? bench.help_open_id : null).toBeTruthy()
  })

  it('clears stale help state so Escape closes only the Provider menu after switching', async () => {
    const { onOpenChange } = renderMenu()

    await screen.findByText('Gemini 3.1 Pro')
    onOpenChange.mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))
    fireEvent.focus(screen.getByRole('button', { name: 'About task rankings' }))
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'All providers' }))

    expect(screen.queryByRole('dialog', { name: 'Filter models' })).toBeNull()
    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()

    const providerMenu = screen.getByRole('menu', { name: 'Choose a provider' })

    fireEvent.keyDown(providerMenu, { key: 'Escape' })

    expect(screen.queryByRole('menu', { name: 'Choose a provider' })).toBeNull()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
    expect(screen.getByRole('button', { name: 'Filter' })).toBeTruthy()
  })

  it('orders favorite rows by the active benchmark sort', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['zeta', 'alpha', 'beta'],
          name: 'Nous',
          slug: 'nous',
          taskRanks: { alpha: { coding: 1 }, zeta: { coding: 2 } }
        }
      ]
    })
    toggleFavoriteModel('nous', 'zeta')
    toggleFavoriteModel('nous', 'alpha')

    renderMenu()

    await screen.findByText('Favorites')

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))
    fireEvent.click(screen.getByRole('radio', { name: 'Coding tasks' }))

    await waitFor(() => {
      const rows = screen
        .getAllByRole('menuitem')
        .map(row => row.textContent?.toLowerCase() ?? '')
        .filter(text => /alpha|zeta/.test(text))

      expect(rows[0]).toContain('alpha')
      expect(rows[1]).toContain('zeta')
    })
  })

  it('orders ranked models by Coding tasks without fabricating scores', async () => {
    getGlobalModelOptions.mockResolvedValue({
      providers: [
        {
          models: ['zeta', 'alpha', 'beta'],
          name: 'Nous',
          slug: 'nous',
          taskRanks: { alpha: { coding: 2 }, beta: { coding: 1 }, zeta: { coding: 3 } }
        }
      ]
    })

    renderMenu()

    await screen.findByText('Zeta')
    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))
    fireEvent.click(screen.getByRole('radio', { name: 'Coding tasks' }))

    await waitFor(() => {
      const labels = screen
        .getAllByRole('menuitem')
        .map(row => row.textContent?.toLowerCase() ?? '')
        .filter(text => /alpha|beta|zeta/.test(text))

      expect(labels[0]).toContain('beta')
      expect(labels[1]).toContain('alpha')
      expect(labels[2]).toContain('zeta')
    })
  })

  it('marks both label headings (Favorites) and collapsible provider headers with the Portal heading hook', async () => {
    toggleFavoriteModel('google', 'gemini-2.5-flash')
    renderMenu()

    const favoritesHeading = await screen.findByText('Favorites')
    const googleHeading = screen.getByText('Google').closest('[role="menuitem"]')

    expect(favoritesHeading.closest('[data-model-picker-heading="true"]')).toBeTruthy()
    expect(googleHeading?.getAttribute('data-model-picker-heading')).toBe('true')

    const floatingCss = readFileSync(resolve(__dirname, '../../../redesign/portal-floating.css'), 'utf8')

    expect(floatingCss).toContain('[data-model-picker-heading]')
    expect(floatingCss).toContain('text-transform: none;')
    expect(floatingCss).toContain('letter-spacing: 0;')
    expect(floatingCss).toContain('font-size: var(--portal-type-compact-size);')
  })

  it('defines opaque dark floating surface tokens for picker consumers without altering --portal-surface-elevated', () => {
    const rawCss = readFileSync(resolve(__dirname, '../../../redesign/tokens/raw.css'), 'utf8')
    const colorCss = readFileSync(resolve(__dirname, '../../../redesign/tokens/color.css'), 'utf8')
    const floatingCss = readFileSync(resolve(__dirname, '../../../redesign/portal-floating.css'), 'utf8')
    const filtersCss = readFileSync(resolve(__dirname, '../model-picker-filters.css'), 'utf8')

    expect(rawCss).toContain('--portal-raw-floating-dark: #202033;')
    expect(colorCss).toContain('--portal-surface-elevated: var(--portal-raw-elevated-dark);')
    expect(colorCss).toContain('--portal-surface-floating: var(--portal-raw-floating-dark);')
    expect(colorCss).toContain('--portal-surface-floating: var(--portal-surface-elevated);')
    expect(colorCss).toContain('--portal-surface-floating: var(--ui-bg-elevated);')
    expect(colorCss).toContain('--portal-stroke-floating-menu: var(--portal-raw-ink-14);')
    expect(floatingCss).toContain('background-color: var(--portal-surface-floating);')
    expect(floatingCss).toContain('border: 1px solid var(--portal-stroke-floating-menu);')
    // Global dialogs and toasts stay on --portal-surface-elevated.
    expect(floatingCss).toMatch(
      /\[data-slot='dialog-content'\][\s\S]*background-color: var\(--portal-surface-elevated\);/
    )
    expect(filtersCss).toContain('background: var(--portal-surface-floating);')
    expect(filtersCss).toContain('border: 1px solid var(--portal-stroke-floating-menu);')
  })
})
