// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent, DropdownMenuSearch } from '@/components/ui/dropdown-menu'
import type { HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'
import { I18nProvider } from '@/i18n'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $localSetupOfferDismissed } from '@/store/local-setup-offer'
import { $connection } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'
import type { LocalCatalogModel, LocalModelsStatus } from '@/types/hermes'

import { LocalSetupMenuRow } from './local-setup-menu-row'

const backend = vi.hoisted(() => ({ catalog: vi.fn(), status: vi.fn() }))
const routes = vi.hoisted(() => ({ requestRoute: vi.fn() }))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  getLocalCatalog: () => backend.catalog(),
  getLocalModelsStatus: () => backend.status()
}))

vi.mock('@/store/recovery-requests', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestRoute: routes.requestRoute
}))

stubResizeObserver()
stubMenuDomApis()

const MODEL = {
  display_name: 'Qwen3.6 35B-A3B',
  fits: true,
  id: 'qwen3.6-35b-a3b',
  recommended: true,
  size_label: '30.7 GB'
} as unknown as LocalCatalogModel

const LOCAL = { baseUrl: 'http://127.0.0.1:1', isFullscreen: false, mode: 'local' } as HermesConnection

function renderRow() {
  return render(
    <I18nProvider>
      <DropdownMenu modal={false} open>
        <DropdownMenuContent>
          <LocalSetupMenuRow />
          <DropdownMenuSearch />
        </DropdownMenuContent>
      </DropdownMenu>
    </I18nProvider>
  )
}

describe('LocalSetupMenuRow', () => {
  beforeEach(() => {
    backend.status.mockResolvedValue({ models: [], runtime_installed: false } as unknown as LocalModelsStatus)
    backend.catalog.mockResolvedValue({ models: [MODEL] })
    $localModelsEnabled.set(true)
    $connection.set(LOCAL)
    $localSetupOfferDismissed.set(false)
  })

  afterEach(() => {
    cleanup()
    routes.requestRoute.mockReset()
    backend.catalog.mockReset()
    backend.status.mockReset()
    $connection.set(null)
    window.localStorage.clear()
  })

  it('dismisses from the item under Set up without opening Settings', async () => {
    renderRow()

    fireEvent.click(await screen.findByRole('menuitem', { name: 'Dismiss' }))

    await waitFor(() => expect(screen.queryByText(/fits this machine/)).toBeNull())
    expect($localSetupOfferDismissed.get()).toBe(true)
    expect(routes.requestRoute).not.toHaveBeenCalled()
  })

  it('dismisses from the keyboard and hands focus back to the search field', async () => {
    renderRow()

    const dismiss = await screen.findByRole('menuitem', { name: 'Dismiss' })

    dismiss.focus()
    fireEvent.keyDown(dismiss, { key: 'Enter' })

    await waitFor(() => expect(screen.queryByText(/fits this machine/)).toBeNull())
    expect($localSetupOfferDismissed.get()).toBe(true)
    expect(routes.requestRoute).not.toHaveBeenCalled()

    const search = screen.getByRole('textbox')

    expect(search.ownerDocument.activeElement).toBe(search)
  })

  it('stays hidden on the next menu open once dismissed', async () => {
    $localSetupOfferDismissed.set(true)
    renderRow()

    // The mount re-reads eligibility; let that read settle before asserting it never happened.
    await act(async () => {})
    expect(backend.status).not.toHaveBeenCalled()
    expect(screen.queryByText(/fits this machine/)).toBeNull()
  })
})
