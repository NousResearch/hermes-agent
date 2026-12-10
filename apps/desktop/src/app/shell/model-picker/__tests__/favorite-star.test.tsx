/**
 * HADESK-579 — the favorite star on model rows.
 *
 * Two promises live here: the solid glyph must read as the outline star's
 * filled twin, and an unstarred row hides its outline at rest (revealed on row
 * hover, keyboard row focus, or the button's own focus ring) without shifting
 * the model name. jsdom never loads the portal stylesheet, so these tests pin
 * the DOM contract the portal rule in `model-picker-filters.css` keys on:
 * `.mp-favorite-star[data-favorite]`, the fixed 1rem box, and the aria state.
 */
vi.mock('@/store/profile', async (): Promise<object> => {
  const { atom } = await import('nanostores')

  return { $activeGatewayProfile: atom<string>('default') }
})
vi.mock('@/store/session', async (): Promise<object> => {
  const { atom } = await import('nanostores')

  return { $connection: atom(null), $defaultReasoningEffort: atom<string>('') }
})

import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { queryClient } from '@/lib/query-client'
import { $favoriteModels, favoriteModelKey, toggleFavoriteModel } from '@/store/favorite-models'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { localModelsKey, localModelsOwner } from '@/store/local-runtime-jobs'
import { $visibleModels } from '@/store/model-visibility'
import { $shellChoice } from '@/store/shell-variant'
import type { LocalRuntimeJob } from '@/types/hermes'

import { ModelCatalogMenu, ModelMenuCloseContext, type ModelMenuController } from '../../model-catalog-menu'
import { resetRecentModels } from '../filter-state'
import { resetWebTelemetry } from '../telemetry'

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
    providers: [{ models: ['gemini-3.1-pro', 'gemini-2.5-flash'], name: 'Google', slug: 'google' }]
  })
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  $favoriteModels.set([])
  $shellChoice.set(null)
  resetRecentModels()
  resetWebTelemetry()
  vi.clearAllMocks()
})

function renderMenu() {
  const controller: ModelMenuController = {
    applyPreset: vi.fn(),
    current: { effort: '', fast: false, model: 'gemini-3.1-pro', provider: 'google' },
    presetFor: () => ({}),
    select: vi.fn(),
    setOptions: vi.fn()
  }

  render(
    <QueryClientProvider client={queryClient}>
      <ModelMenuCloseContext.Provider value={closeMenu}>
        <DropdownMenu modal={false} open>
          <DropdownMenuContent>
            <ModelCatalogMenu controller={controller} />
          </DropdownMenuContent>
        </DropdownMenu>
      </ModelMenuCloseContext.Provider>
    </QueryClientProvider>
  )
}

async function renderWithFavorite() {
  toggleFavoriteModel('google', 'gemini-2.5-flash')
  renderMenu()
  await screen.findByText('Favorites')
}

describe('the portal favorite star', () => {
  it('marks an unstarred row as revealed-on-demand without moving the name', async () => {
    renderMenu()

    const row = (await screen.findByText('Gemini 3.1 Pro')).closest(
      '[data-slot="dropdown-menu-sub-trigger"]'
    ) as HTMLElement
    const star = within(row).getByRole('button', { name: 'Add to favorites' })

    expect(star.dataset.favorite).toBe('false')
    expect(star.className).toContain('mp-favorite-star')
    expect(star.getAttribute('aria-pressed')).toBe('false')
    // The 1rem box stays in flow, so fading the glyph in cannot shift the name.
    expect(star.className).toContain('size-4')
    expect(star.className).toContain('shrink-0')
  })

  it('keeps a starred row solid at rest and leaves the base star hollow', async () => {
    await renderWithFavorite()

    const favorite = screen.getByRole('button', { name: 'Remove from favorites' })
    const plain = screen.getAllByRole('button', { name: 'Add to favorites' })[0]

    expect(favorite.dataset.favorite).toBe('true')
    expect(favorite.getAttribute('aria-pressed')).toBe('true')
    expect(favorite.querySelector('svg')?.dataset.pixelIcon).toBe('star-filled')
    expect(plain.querySelector('svg')?.dataset.pixelIcon).toBe('star')

    // Filled, not merely re-classed: the solid twin is its own geometry.
    const solid = favorite.querySelector('path')?.getAttribute('d')
    const hollow = plain.querySelector('path')?.getAttribute('d')

    expect(solid).toBeTruthy()
    expect(solid).not.toBe(hollow)
  })

  it('toggles the favorite and the star’s accessible state on click', async () => {
    renderMenu()

    const row = (await screen.findByText('Gemini 3.1 Pro')).closest(
      '[data-slot="dropdown-menu-sub-trigger"]'
    ) as HTMLElement
    const star = within(row).getByRole('button', { name: 'Add to favorites' })

    fireEvent.click(star)

    await waitFor(() => {
      expect($favoriteModels.get()).toContain(favoriteModelKey('google', 'gemini-3.1-pro'))
    })

    const starred = screen.getByRole('button', { name: 'Remove from favorites' })

    expect(starred.dataset.favorite).toBe('true')
    expect(starred.getAttribute('aria-pressed')).toBe('true')
    expect(starred.querySelector('svg')?.dataset.pixelIcon).toBe('star-filled')
  })
})
