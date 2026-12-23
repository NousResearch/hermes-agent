import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { $commandPaletteOpen, closeCommandPalette, openCommandPalette } from '@/store/command-palette'
import { stubMenuDomApis } from '@/test/jsdom'

import { CommandPalette } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getHermesConfigRecord: vi.fn(async () => ({})),
  listAllProfileSessions: vi.fn(async () => ({ sessions: [] }))
}))
vi.mock('@/themes/context', () => ({
  useTheme: () => ({
    availableThemes: [],
    clearThemePreview: vi.fn(),
    mode: 'dark',
    previewTheme: vi.fn(),
    resolvedMode: 'dark',
    setMode: vi.fn(),
    setTheme: vi.fn(),
    themeName: 'nous'
  })
}))
vi.mock('../settings/use-settings-search', () => ({
  useSettingsSearchCatalog: () => ({
    configEntries: [],
    credentialEntries: [],
    pluginEntries: [],
    settingEntries: [],
    subpageEntries: []
  })
}))

stubMenuDomApis()

afterEach(() => {
  cleanup()
  closeCommandPalette()
  vi.restoreAllMocks()
})

function renderPalette() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <CommandPalette />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

it('skips exit timer while closed and skips redundant page-effect focus on open', () => {
  const origFocus = HTMLInputElement.prototype.focus
  const ownFocusCalls: Array<FocusOptions | undefined> = []

  vi.spyOn(HTMLInputElement.prototype, 'focus').mockImplementation(function (this: HTMLInputElement, opts?: FocusOptions) {
    if ((new Error().stack ?? '').includes('command-palette/index.tsx')) {
      ownFocusCalls.push(opts)
    }

    return origFocus.call(this, opts)
  })
  const timerSpy = vi.spyOn(globalThis, 'setTimeout')

  renderPalette()
  expect(screen.queryByRole('dialog')).toBeNull()
  // Closed mount must not arm EXIT_FALLBACK_MS (1000ms) while unmounted.
  expect(timerSpy.mock.calls.filter(([, ms]) => ms === 1000)).toHaveLength(0)

  act(() => {
    openCommandPalette()
  })

  const input = screen.getByRole<HTMLInputElement>('combobox')
  expect(screen.getByRole('dialog')).toBeTruthy()
  expect(globalThis.document.activeElement).toBe(input)
  // Radix focuses the input on mount; CommandPaletteBody's page effect must not call focus() again.
  expect(ownFocusCalls).toEqual([])
})

it('remounts a clean search state when reopened immediately', () => {
  $commandPaletteOpen.set(true)
  renderPalette()

  const input = screen.getByRole<HTMLInputElement>('combobox')
  fireEvent.change(input, { target: { value: 'settings' } })
  expect(input.value).toBe('settings')

  act(() => {
    closeCommandPalette()
  })
  act(() => {
    openCommandPalette()
  })

  expect(screen.getByRole<HTMLInputElement>('combobox').value).toBe('')
})
