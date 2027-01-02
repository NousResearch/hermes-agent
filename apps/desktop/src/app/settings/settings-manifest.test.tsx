import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TEST_CATALOGS } from '@/i18n/catalogs.test-util'
import { normalize } from '@/lib/text'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { appearanceAdvancedCopy } from './appearance-advanced-copy'
import { appearanceOverviewCopy } from './appearance-overview-copy'
import { AppearanceSettings } from './appearance-settings'
import { SETTING_IDS, settingElementId, type SettingSearchTarget, settingSearchTargets } from './settings-manifest'

/** The palette's own AND ranking: every word must appear in the label, description or keywords. */
const paletteMatches = (target: SettingSearchTarget, query: string): boolean => {
  const terms = normalize(query).split(/\s+/).filter(Boolean)
  const haystack = normalize([target.label, target.description ?? '', ...target.keywords].join(' '))

  return terms.every(term => haystack.includes(term))
}

const matchedIds = (query: string): string[] =>
  settingSearchTargets(TEST_CATALOGS.en)
    .filter(target => paletteMatches(target, query))
    .map(target => target.id)

const target = (id: string): SettingSearchTarget =>
  settingSearchTargets(TEST_CATALOGS.en).find(candidate => candidate.id === id)!

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.unstubAllGlobals()
})

describe('the redesign’s settings in search', () => {
  it('finds the routine tray preference apart from native job alerts', () => {
    const id = SETTING_IDS.notifications.routineResultsInTray
    expect(matchedIds('routine tray')).toContain(id)
    expect(target(id).label).toBe(TRANSLATIONS.en.settings.notifications.routineResultsInTray)
  })

  it('finds Interface mode by a locale’s own mode names', () => {
    const t = TEST_CATALOGS.zh
    const row = settingSearchTargets(t, true, 'zh').find(target => target.id === SETTING_IDS.appearance.interfaceMode)!

    for (const query of [
      t.interfaceMode.title,
      t.interfaceMode.simple.label,
      t.interfaceMode.advanced.label,
      t.interfaceMode.actions.switchToSimple,
      t.interfaceMode.actions.switchToAdvanced
    ]) {
      expect(paletteMatches(row, query), query).toBe(true)
    }
  })

  it('still finds renamed rows by their classic names', () => {
    for (const [query, id] of [
      ['Intro Splash', SETTING_IDS.appearance.introSplash],
      ['UI Scale', SETTING_IDS.appearance.uiScale],
      ['Tool Call Display', SETTING_IDS.appearance.toolView],
      ['Inline Embeds', SETTING_IDS.appearance.embeds]
    ] as const) {
      expect(matchedIds(query), query).toContain(id)
    }
  })

  it('finds where links open by the words people search for', () => {
    vi.stubGlobal('hermesDesktop', {})

    for (const query of ['browser', 'links', 'external', 'default browser']) {
      expect(matchedIds(query), query).toContain(SETTING_IDS.advanced.alwaysExternalLinks)
    }
  })

  it('uses the redesign words from the same copy modules the pages read', () => {
    const advanced = appearanceAdvancedCopy('en')
    const overview = appearanceOverviewCopy('en')

    expect(target(SETTING_IDS.appearance.introSplash).label).toBe(advanced.welcome[0])
    expect(target(SETTING_IDS.appearance.uiScale).label).toBe(advanced.interfaceScale[0])
    expect(target(SETTING_IDS.appearance.toolView).label).toBe(advanced.toolCalls[0])
    expect(target(SETTING_IDS.appearance.embeds).label).toBe(advanced.linkPreviews[0])
    expect(target(SETTING_IDS.appearance.readingWidth).label).toBe(advanced.readingWidth[0])
    expect(target(SETTING_IDS.appearance.artwork).label).toBe(overview.artwork)
  })

  it('finds a row by either shell’s name in either shell', () => {
    for (const [query, id] of [
      ['Tips & guided tours', SETTING_IDS.appearance.tips],
      ['Session List Density', SETTING_IDS.appearance.sessionDensity],
      ['Collapse thinking by default', SETTING_IDS.appearance.reasoningCollapsed],
      ['Fold finished turns into one line', SETTING_IDS.appearance.turnWorkFold]
    ] as const) {
      expect(matchedIds(query), query).toContain(id)
    }

    $shellChoice.set(false)

    for (const [query, id] of [
      ['Welcome screen', SETTING_IDS.appearance.introSplash],
      ['Link previews', SETTING_IDS.appearance.embeds],
      ['Interface scale', SETTING_IDS.appearance.uiScale],
      ['Tips & guided tours', SETTING_IDS.appearance.tips]
    ] as const) {
      expect(matchedIds(query), query).toContain(id)
    }
  })

  it('names the overview’s text size the way the overview does', () => {
    expect(target(SETTING_IDS.appearance.chatTextScale).label).toBe(appearanceOverviewCopy('en').size)
  })

  it('keeps classic’s labels and leaves the redesign-only rows out of classic', () => {
    $shellChoice.set(false)

    expect(target(SETTING_IDS.appearance.introSplash).label).toBe(TEST_CATALOGS.en.settings.appearance.introSplashTitle)
    expect(target(SETTING_IDS.appearance.uiScale).label).toBe(TEST_CATALOGS.en.settings.appearance.uiScaleTitle)
    expect(target(SETTING_IDS.appearance.embeds).label).toBe(TEST_CATALOGS.en.settings.appearance.embedsTitle)
    expect(target(SETTING_IDS.appearance.chatTextScale).label).toBe(
      TEST_CATALOGS.en.settings.appearance.chatTextScaleTitle
    )
    expect(settingSearchTargets(TEST_CATALOGS.en).map(row => row.id)).not.toContain(
      SETTING_IDS.appearance.readingWidth
    )
    expect(settingSearchTargets(TEST_CATALOGS.en).map(row => row.id)).not.toContain(SETTING_IDS.appearance.artwork)
  })
})

function renderPage(subpage?: string, route = '/settings?tab=config:appearance') {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <QueryClientProvider client={new QueryClient()}>
        <ThemeProvider>
          <AppearanceSettings subpage={subpage} />
        </ThemeProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

const byId = (id: string) => window.document.getElementById(settingElementId(id))

describe('the redesign’s deep-link anchors', () => {
  beforeEach(() => {
    Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  })

  it('anchors reading width on the row that draws it', () => {
    renderPage('window-layout')

    const row = byId(SETTING_IDS.appearance.readingWidth)

    expect(row).not.toBeNull()
    expect(row?.textContent).toContain('Reading width')
  })

  it('anchors artwork on the overview toggle', () => {
    renderPage('general', '/settings?tab=config:appearance&page=general&setting=appearance.artwork')

    const row = byId(SETTING_IDS.appearance.artwork)

    expect(row).not.toBeNull()
    expect(row?.textContent).toContain(appearanceOverviewCopy('en').artwork)
  })

  it('anchors composer autopredict on classic’s chat-display page', () => {
    $shellChoice.set(false)
    renderPage('chat-display')

    const row = byId(SETTING_IDS.appearance.composerAutopredict)

    expect(row).not.toBeNull()
    expect(row?.textContent).toContain(TEST_CATALOGS.en.settings.appearance.composerAutopredictTitle)
  })

  it('highlights an advanced row directly on the flattened overview', async () => {
    const { container } = renderPage(
      'general',
      '/settings?tab=config:appearance&page=general&setting=appearance.reading-width'
    )
    const row = byId(SETTING_IDS.appearance.readingWidth)

    expect(container.querySelector('details')).toBeNull()
    await waitFor(() => expect(row?.classList.contains('setting-field-highlight')).toBe(true))
  })

  it('highlights a row on the overview itself without a disclosure', async () => {
    const { container } = renderPage(
      'general',
      '/settings?tab=config:appearance&page=general&setting=appearance.artwork'
    )
    const row = byId(SETTING_IDS.appearance.artwork)

    expect(container.querySelector('details')).toBeNull()
    await waitFor(() => expect(row?.classList.contains('setting-field-highlight')).toBe(true))
  })
})

describe('classic compatibility and live shell switching', () => {
  it('keeps "User Message Bubble" and localized classic labels searchable under portal', () => {
    const enTargets = settingSearchTargets(TEST_CATALOGS.en, true, 'en')
    const bubble = enTargets.find(target => target.id === SETTING_IDS.appearance.userBubble)

    expect(bubble?.label).toBe('Message bubble transparency')
    expect(bubble && paletteMatches(bubble, 'User Message Bubble')).toBe(true)

    const deTargets = settingSearchTargets(TEST_CATALOGS.de, true, 'de')
    const deSplash = deTargets.find(target => target.id === SETTING_IDS.appearance.introSplash)

    expect(deSplash && paletteMatches(deSplash, TEST_CATALOGS.de.settings.appearance.introSplashTitle)).toBe(true)
  })

  it('drops the rows the Portal no longer draws from its search', () => {
    const portalIds = settingSearchTargets(TEST_CATALOGS.en, true, 'en').map(target => target.id)
    const classicIds = settingSearchTargets(TEST_CATALOGS.en, false, 'en').map(target => target.id)

    expect(portalIds).not.toContain(SETTING_IDS.appearance.appActions)
    expect(portalIds).not.toContain(SETTING_IDS.appearance.tabStrip)
    expect(portalIds).not.toContain(SETTING_IDS.appearance.vibeHearts)

    // Classic still renders those rows, so they stay searchable there.
    expect(classicIds).toContain(SETTING_IDS.appearance.appActions)
    expect(classicIds).toContain(SETTING_IDS.appearance.tabStrip)
    expect(classicIds).toContain(SETTING_IDS.appearance.vibeHearts)
  })
})

describe('gateway autostart search availability', () => {
  const originalDesktop = window.hermesDesktop
  const searchIds = (portal: boolean) => settingSearchTargets(TEST_CATALOGS.en, portal, 'en').map(target => target.id)

  afterEach(() => {
    window.hermesDesktop = originalDesktop
    $connection.set(null)
  })

  it('offers the startup hit only to a native window on the local gateway', () => {
    window.hermesDesktop = {
      ...originalDesktop,
      gatewayService: { get: vi.fn(), set: vi.fn(), onChanged: vi.fn(() => () => undefined) }
    }

    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    expect(searchIds(false)).toContain(SETTING_IDS.gateway.gatewayAutostart)
    expect(searchIds(true)).toContain(SETTING_IDS.system.gatewayAutostart)

    for (const mode of ['remote', 'ssh', 'cloud']) {
      $connection.set({ connectionId: mode, mode } as never)
      expect(searchIds(false)).not.toContain(SETTING_IDS.gateway.gatewayAutostart)
      expect(searchIds(true)).not.toContain(SETTING_IDS.system.gatewayAutostart)
    }

    $connection.set(null)
    expect(searchIds(false)).not.toContain(SETTING_IDS.gateway.gatewayAutostart)
  })
})
