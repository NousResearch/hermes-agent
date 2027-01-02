import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { I18nProvider } from '@/i18n'
import { $backgroundSummaries } from '@/store/background-summary'
import { setInterfaceMode } from '@/store/interface-mode'

import { ComposerStatusStack } from './index'

const SID = 'sess-background-summary'
const LABEL = 'Summarizing earlier messages in the background'

describe('background summary row', () => {
  beforeEach(() => {
    vi.useFakeTimers({ now: 1_700_000_424_000 })
    $backgroundSummaries.set({ 'another-chat': 1_700_000_000_000 })
  })

  afterEach(() => {
    cleanup()
    $backgroundSummaries.set({})
    setInterfaceMode('advanced')
    vi.useRealTimers()
  })

  it.each(['simple', 'advanced'] as const)("shows its own chat's summary with its age in the %s layout", mode => {
    setInterfaceMode(mode)
    render(
      <MemoryRouter initialEntries={['/settings']}>
        <I18nProvider configClient={null} initialLocale="en">
          <PaneVisibleContext.Provider value>
            <ComposerStatusStack queue={null} sessionId={SID} />
          </PaneVisibleContext.Provider>
        </I18nProvider>
      </MemoryRouter>
    )
    expect(screen.queryByText(LABEL)).toBeNull()

    act(() => $backgroundSummaries.set({ [SID]: 1_700_000_000_000 }))
    const line = screen.getByRole('status', { name: LABEL })
    expect(line.querySelector('[data-slot="activity-timer"]')?.textContent).toBe('7:04')

    act(() => $backgroundSummaries.set({}))
    expect(screen.queryByText(LABEL)).toBeNull()
  })
})
