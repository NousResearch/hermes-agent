import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { onReleaseTypingFocus } from '@/components/ui/keyboard-first'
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
  const dialog = screen.getByRole('dialog')
  expect(dialog.getAttribute('aria-modal')).toBe('true')
  expect(globalThis.document.activeElement).toBe(input)
  // Radix focuses the input on mount; CommandPaletteBody's page effect must not call focus() again.
  expect(ownFocusCalls).toEqual([])
  expect(globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')).not.toBeNull()
  expect(globalThis.document.body.hasAttribute('data-hermes-drag-lock')).toBe(true)
  expect(globalThis.document.body.className).toBe('')
  expect(globalThis.document.body.style.pointerEvents).toBe('')
  expect(globalThis.document.body.hasAttribute('data-scroll-locked')).toBe(false)

  // Focus staying on/moving to an outside button must not immediately dismiss the palette.
  const outside = globalThis.document.createElement('button')
  globalThis.document.body.append(outside)
  fireEvent.focusIn(outside)
  expect(screen.getByRole('dialog')).toBeTruthy()
  outside.remove()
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

it('traps Tab, ignores outside right-click, dismisses on scrim click or Escape, and returns typing focus', async () => {
  const composer = globalThis.document.createElement('input')
  globalThis.document.body.append(composer)
  const onComposerKey = vi.fn()
  composer.addEventListener('keydown', onComposerKey)
  const stopRelease = onReleaseTypingFocus(() => composer.focus())
  composer.focus()

  renderPalette()
  act(() => {
    openCommandPalette()
  })

  const dialog = screen.getByRole('dialog')
  const input = screen.getByRole<HTMLInputElement>('combobox')
  expect(dialog.getAttribute('aria-modal')).toBe('true')
  expect(globalThis.document.activeElement).toBe(input)

  fireEvent.keyDown(globalThis.document.activeElement!, { key: 'x' })
  expect(onComposerKey).not.toHaveBeenCalled()

  const tab = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Tab' })
  dialog.dispatchEvent(tab)
  expect(tab.defaultPrevented).toBe(true)

  await new Promise(resolve => window.setTimeout(resolve, 0))
  const scrim = globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')!

  const rightDown = new PointerEvent('pointerdown', { bubbles: true, button: 2, cancelable: true, pointerType: 'mouse' })
  scrim.dispatchEvent(rightDown)
  expect(rightDown.defaultPrevented).toBe(true)
  expect($commandPaletteOpen.get()).toBe(true)

  const leftDown = new PointerEvent('pointerdown', { bubbles: true, button: 0, cancelable: true, pointerType: 'mouse' })
  act(() => {
    scrim.dispatchEvent(leftDown)
    // DialogContentImpl sets deferPointerDownOutside: true, so left-click dismisses on click.
    fireEvent.click(scrim)
  })
  expect(leftDown.defaultPrevented).toBe(true)
  expect($commandPaletteOpen.get()).toBe(false)
  expect(globalThis.document.activeElement).toBe(composer)

  // Reopen, dismiss with Escape, and verify typing focus returns via releaseTypingFocus().
  act(() => {
    openCommandPalette()
  })
  expect(globalThis.document.activeElement).toBe(screen.getByRole('combobox'))

  act(() => {
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
  })
  expect($commandPaletteOpen.get()).toBe(false)
  expect(globalThis.document.activeElement).toBe(composer)
  stopRelease()
  composer.remove()
})

it('reclaims focus from background composer retries and stays native modal over an existing modal layer', async () => {
  const composer = globalThis.document.createElement('input')
  globalThis.document.body.append(composer)
  composer.focus()

  renderPalette()
  act(() => {
    openCommandPalette()
  })

  const input = screen.getByRole<HTMLInputElement>('combobox')
  const dialog = screen.getByRole('dialog')
  expect(globalThis.document.activeElement).toBe(input)
  expect(dialog.className).toContain('pointer-events-auto')

  // Simulate classic composer focus retry stealing focus while palette is open.
  act(() => {
    composer.focus()
  })
  expect(globalThis.document.activeElement).toBe(input)

  act(() => {
    fireEvent.keyDown(dialog, { key: 'Escape' })
  })
  expect($commandPaletteOpen.get()).toBe(false)

  // Simulate an active modal Dialog/Sheet holding body scroll lock.
  globalThis.document.body.setAttribute('data-scroll-locked', '1')
  act(() => {
    openCommandPalette()
  })
  expect(globalThis.document.querySelector('[data-slot="menu-backdrop-scrim"]')).toBeNull()
  act(() => {
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
  })
  globalThis.document.body.removeAttribute('data-scroll-locked')
  composer.remove()
})
