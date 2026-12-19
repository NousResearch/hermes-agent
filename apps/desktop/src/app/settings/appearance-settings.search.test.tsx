// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $commandPaletteOpen, $commandPalettePage, $commandPaletteSeed } from '@/store/command-palette'
import { $portalAccent, installPortalAccentAttribute } from '@/store/portal-accent'
import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { appearanceSearchEntries } from './appearance-search'
import { AppearanceSettings } from './appearance-settings'

const initialChoice = $shellChoice.get()

beforeEach(() => {
  $shellChoice.set(true)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  $portalAccent.set('blue')
  $shellChoice.set(initialChoice)
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
})

function LocationProbe() {
  const { pathname, search } = useLocation()

  return <output data-testid="location">{`${pathname}${search}`}</output>
}

function renderPage(subpage?: string) {
  return render(
    <MemoryRouter initialEntries={['/settings?tab=appearance']}>
      <LocationProbe />
      <QueryClientProvider client={new QueryClient()}>
        <ThemeProvider>
          <AppearanceSettings subpage={subpage} />
        </ThemeProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

it('previews valid edits in Appearance, reverts on Escape, and saves only on Apply', async () => {
  const root = document.createElement('div')
  const stop = installPortalAccentAttribute(root)
  try {
    renderPage()
    const picker = screen.getByRole('button', { name: 'Custom color' })
    fireEvent.click(picker)
    fireEvent.change(screen.getByRole('textbox', { name: 'Hex' }), { target: { value: '#17a397' } })
    expect(root.style.getPropertyValue('--portal-custom-accent')).toBe('#17a397')
    expect($portalAccent.get()).toBe('blue')

    fireEvent.keyDown(document, { key: 'Escape' })
    expect(root.style.getPropertyValue('--portal-custom-accent')).toBe('')

    fireEvent.click(picker)
    fireEvent.change(screen.getByRole('textbox', { name: 'Hex' }), { target: { value: '#cb7862' } })
    fireEvent.click(screen.getByRole('button', { name: 'Apply' }))
    expect(root.style.getPropertyValue('--portal-custom-accent')).toBe('#cb7862')
    expect($portalAccent.get()).toBe('#cb7862')
  } finally {
    stop()
  }
})

it('lets the screen eyedropper stage a custom accent in Settings › Appearance', async () => {
  vi.stubGlobal(
    'EyeDropper',
    class {
      async open() {
        return { sRGBHex: '#17a397' }
      }
    }
  )
  renderPage()
  fireEvent.click(screen.getByRole('button', { name: 'Custom color' }))
  fireEvent.click(screen.getByRole('button', { name: 'Eyedropper' }))

  const hex = screen.getByRole('textbox', { name: 'Hex' }) as HTMLInputElement
  await waitFor(() => expect(hex.value).toBe('#17a397'))
  expect($portalAccent.get()).toBe('blue')
  fireEvent.click(screen.getByRole('button', { name: 'Apply' }))
  expect($portalAccent.get()).toBe('#17a397')
})

describe('Appearance page search', () => {
  it('searches every subpage and labels a hit with the page it lives on', () => {
    renderPage('typography')

    const field = screen.getByPlaceholderText('Search appearance…')

    fireEvent.change(field, { target: { value: 'backdrop' } })

    // The hit lives on Window & layout, not the Typography page being viewed.
    expect(screen.getByRole('heading', { name: 'Window & layout' })).toBeTruthy()
    expect(screen.getByText('Chat Backdrop')).toBeTruthy()
    expect(screen.queryByText('UI Scale')).toBeNull()
  })

  it('clearing the query restores the current subpage', () => {
    renderPage('typography')

    const field = screen.getByPlaceholderText('Search appearance…')

    fireEvent.change(field, { target: { value: 'backdrop' } })
    expect(screen.getByText('Chat Backdrop')).toBeTruthy()

    fireEvent.change(field, { target: { value: '' } })

    expect(screen.queryByText('Chat Backdrop')).toBeNull()
    expect(screen.getByText('UI Scale')).toBeTruthy()
  })

  it('hands the exact query to the full settings search when nothing matches', () => {
    renderPage('typography')

    const field = screen.getByPlaceholderText('Search appearance…')

    fireEvent.change(field, { target: { value: 'zzzz' } })

    expect(screen.getByText('No settings match “zzzz”')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /Search all settings/ }))

    expect($commandPaletteOpen.get()).toBe(true)
    expect($commandPalettePage.get()).toBe('settings')
    expect($commandPaletteSeed.get()).toBe('zzzz')
  })

  it('clears the query when a hit is chosen so the target page is revealed', () => {
    renderPage('typography')

    const field = screen.getByPlaceholderText('Search appearance…') as HTMLInputElement

    fireEvent.change(field, { target: { value: 'backdrop' } })
    fireEvent.click(screen.getByRole('button', { name: /Chat Backdrop/ }))

    expect(field.value).toBe('')
    expect(screen.queryByRole('heading', { name: 'Window & layout' })).toBeNull()
    expect(screen.getByText('UI Scale')).toBeTruthy()
  })

  it('opens the folded Advanced list and flashes a hit that lives inside it', async () => {
    const { container } = renderPage('general')
    const field = screen.getByPlaceholderText('Search appearance…') as HTMLInputElement

    fireEvent.change(field, { target: { value: 'backdrop' } })
    fireEvent.click(screen.getByRole('button', { name: /Chat Backdrop/ }))

    const details = container.querySelector('details')
    const row = container.ownerDocument.getElementById('setting-field-appearance.backdrop')

    // Choosing a hit clears the query and deep-links to the row before it resolves.
    expect(field.value).toBe('')

    const destination = new URL(screen.getByTestId('location').textContent!, 'http://localhost')

    expect(destination.searchParams.get('tab')).toBe('config:appearance')
    expect(destination.searchParams.get('setting')).toBe('appearance.backdrop')

    await waitFor(() => expect(row?.classList.contains('setting-field-highlight')).toBe(true))
    expect(details?.open).toBe(true)
  })

  it('keeps redesign-only rows out of the classic shell', () => {
    const classicIds = appearanceSearchEntries(en, 'en', false).map(entry => entry.id)
    const redesignIds = appearanceSearchEntries(en, 'en', true).map(entry => entry.id)

    expect(classicIds).not.toContain('setting:appearance.reading-width')
    expect(redesignIds).toContain('setting:appearance.reading-width')
  })

  it('hides the dead Tab Strip row in Portal while keeping it in Classic', () => {
    const portalRender = renderPage('window-layout')
    expect(portalRender.container.ownerDocument.getElementById('setting-field-appearance.tab-strip')).toBeNull()
    cleanup()

    $shellChoice.set(false)
    const classicRender = renderPage('window-layout')
    expect(classicRender.container.ownerDocument.getElementById('setting-field-appearance.tab-strip')).not.toBeNull()
  })
})
