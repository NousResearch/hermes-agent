// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $promptPinned } from '@/store/prompt-pin'
import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { AppearanceSettings } from './appearance-settings'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const KEY = 'hermes.desktop.promptPinned'
const initialChoice = $shellChoice.get()

beforeEach(() => {
  $shellChoice.set(true)
  $promptPinned.set(true)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
})

afterEach(() => {
  cleanup()
  $promptPinned.set(true)
  $shellChoice.set(initialChoice)
  localStorage.removeItem(KEY)
})

function LocationProbe() {
  const { pathname, search } = useLocation()

  return <output data-testid="location">{`${pathname}${search}`}</output>
}

function renderAppearance(subpage?: string) {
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

function pinRow(container: HTMLElement) {
  return container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.promptPin))
}

describe('Appearance prompt pin row', () => {
  it('defaults to on and persists an off choice', () => {
    const { container } = renderAppearance()
    const row = pinRow(container)

    expect(row).not.toBeNull()
    const toggle = within(row!).getByRole('switch', { name: 'Pin latest message' })
    expect(toggle.getAttribute('aria-checked')).toBe('true')

    fireEvent.click(toggle)

    expect($promptPinned.get()).toBe(false)
    expect(localStorage.getItem(KEY)).toBe('false')
    expect(toggle.getAttribute('aria-checked')).toBe('false')
  })

  it('shows off when the bubble pin button already saved false', () => {
    $promptPinned.set(false)
    const { container } = renderAppearance()
    const row = pinRow(container)

    expect(row).not.toBeNull()
    const toggle = within(row!).getByRole('switch', { name: 'Pin latest message' })
    expect(toggle.getAttribute('aria-checked')).toBe('false')

    fireEvent.click(toggle)

    expect($promptPinned.get()).toBe(true)
    expect(toggle.getAttribute('aria-checked')).toBe('true')
  })

  it('opens the folded Advanced list when its search hit is chosen', async () => {
    const { container } = renderAppearance()
    const field = screen.getByPlaceholderText('Search appearance…') as HTMLInputElement

    fireEvent.change(field, { target: { value: 'sticky' } })
    fireEvent.click(screen.getByRole('button', { name: /Pin latest message/ }))

    const destination = new URL(screen.getByTestId('location').textContent!, 'http://localhost')

    expect(field.value).toBe('')
    expect(destination.searchParams.get('tab')).toBe('config:appearance')
    expect(destination.searchParams.get('setting')).toBe('appearance.prompt-pin')
    expect(destination.searchParams.get('page')).toBe('general')

    const details = container.querySelector('details')
    const row = pinRow(container)

    await waitFor(() => expect(row?.classList.contains('setting-field-highlight')).toBe(true))
    expect(details?.open).toBe(true)
  })

  it('offers no row in the classic shell', () => {
    $shellChoice.set(false)
    const { container } = renderAppearance('chat-display')

    expect(pinRow(container)).toBeNull()
  })
})
