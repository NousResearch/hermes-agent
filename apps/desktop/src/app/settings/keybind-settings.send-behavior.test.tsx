// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { KeybindSettings } from './keybind-settings'

afterEach(cleanup)

/**
 * Sending is a property of the keyboard, so its controls fold into the Keyboard
 * Shortcuts page as their own collapsible section — one destination, and the
 * control that changes the composer rows sits on the same page as those rows.
 * They briefly had a subpage of their own; a run of unlabelled rows read as part
 * of the shortcut map, while a separate page hid the connection to the map.
 *
 * The search field is what identifies the shortcuts page itself: the section
 * shares the page with it. Uses the real i18n table, so a label that stops
 * resolving fails here instead of silently rendering a key.
 */
describe('send behavior section', () => {
  const open = (subpage?: string) =>
    render(
      <QueryClientProvider client={new QueryClient()}>
        <I18nProvider configClient={null} initialLocale="en">
          <KeybindSettings subpage={subpage} />
        </I18nProvider>
      </QueryClientProvider>
    )

  it('renders the send controls as a section of the shortcuts page', () => {
    open()

    expect(screen.getByPlaceholderText('Search shortcuts…')).toBeTruthy()
    expect(screen.getByText('Send behavior')).toBeTruthy()
  })

  it('no longer owns a subpage: that route falls through to the shortcuts page', () => {
    open('send-behavior')

    expect(screen.getByPlaceholderText('Search shortcuts…')).toBeTruthy()
    expect(screen.getByText('Send behavior')).toBeTruthy()
  })
})
