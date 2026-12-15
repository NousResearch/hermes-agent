// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { Settings2 } from '@/lib/icons'
import { readKey } from '@/lib/storage'
import {
  $composerHistorySuggestions,
  COMPOSER_HISTORY_SUGGESTIONS_KEY,
  setComposerHistorySuggestions
} from '@/store/composer-history-suggestions'
import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { AppearanceAdvancedSettings, AppearanceSettings } from './appearance-settings'
import { SETTING_IDS, settingElementId, settingSearchTargets } from './settings-manifest'
import { filterSettingsSearchEntries, type SettingsSearchEntry } from './settings-search'

// The composer's history suggestions had no off switch: Settings now states the choice, in both
// shells, and it is the same atom the composer reads.

const LABEL = en.settings.appearance.historySuggestionsTitle

afterEach(() => {
  cleanup()
  act(() => {
    setComposerHistorySuggestions(true)
    $shellChoice.set(null)
  })
})

function renderWith(page: React.ReactNode) {
  render(
    <MemoryRouter initialEntries={['/settings?tab=config:appearance']}>
      <QueryClientProvider client={new QueryClient()}>
        <ThemeProvider>{page}</ThemeProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )

  return screen.getByRole('switch', { name: LABEL })
}

describe('Prompt History Suggestions setting', () => {
  it('is on until the user turns it off, and stores the choice', () => {
    const toggle = renderWith(<AppearanceSettings subpage="chat-display" />)

    expect(toggle.getAttribute('aria-checked')).toBe('true')

    fireEvent.click(toggle)

    expect($composerHistorySuggestions.get()).toBe(false)
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(readKey(COMPOSER_HISTORY_SUGGESTIONS_KEY)).toBe('false')

    fireEvent.click(toggle)

    expect($composerHistorySuggestions.get()).toBe(true)
    expect(readKey(COMPOSER_HISTORY_SUGGESTIONS_KEY)).toBe('true')
  })

  it('sits on the row a settings search lands on', () => {
    const toggle = renderWith(<AppearanceSettings subpage="chat-display" />)
    const row = window.document.getElementById(settingElementId(SETTING_IDS.appearance.historySuggestions))

    expect(row?.contains(toggle)).toBe(true)
  })

  it('is drawn by the redesign’s Advanced page too', () => {
    act(() => $shellChoice.set(true))

    const toggle = renderWith(<AppearanceAdvancedSettings />)

    fireEvent.click(toggle)

    expect($composerHistorySuggestions.get()).toBe(false)
  })

  it.each([false, true])('is found by what a user would type (portal: %s)', portal => {
    // The same entries the Settings search builds, through its own matcher.
    const entries: SettingsSearchEntry[] = settingSearchTargets(en, portal, 'en').map(({ id, view, ...entry }) => ({
      ...entry,
      context: view,
      icon: Settings2,
      id: `setting:${id}`,
      target: { setting: id, view }
    }))

    const found = (query: string) =>
      filterSettingsSearchEntries(entries, query).find(
        entry => entry.id === `setting:${SETTING_IDS.appearance.historySuggestions}`
      )

    for (const query of ['autocomplete', 'ghost text', 'prompt history']) {
      expect(found(query)?.label, query).toBe(LABEL)
    }
  })
})
