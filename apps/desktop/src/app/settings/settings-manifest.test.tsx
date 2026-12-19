import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TRANSLATIONS } from '@/i18n'
import { normalize } from '@/lib/text'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { appearanceAdvancedCopy } from './appearance-advanced-copy'
import { appearanceOverviewCopy } from './appearance-overview-copy'
import { AppearanceSettings } from './appearance-settings'
import {
  SETTING_IDS,
  settingDefinition,
  settingElementId,
  type SettingSearchTarget,
  settingSearchTargets
} from './settings-manifest'
import { settingsSubpageForTarget } from './subpages'

/** The palette's own AND ranking: every word must appear in the label, description or keywords. */
const paletteMatches = (target: SettingSearchTarget, query: string): boolean => {
  const terms = normalize(query).split(/\s+/).filter(Boolean)
  const haystack = normalize([target.label, target.description ?? '', ...target.keywords].join(' '))

  return terms.every(term => haystack.includes(term))
}

const matchedIds = (query: string): string[] =>
  settingSearchTargets(TRANSLATIONS.en)
    .filter(target => paletteMatches(target, query))
    .map(target => target.id)

const target = (id: string): SettingSearchTarget =>
  settingSearchTargets(TRANSLATIONS.en).find(candidate => candidate.id === id)!

const REDESIGN_QUERIES: ReadonlyArray<readonly [query: string, id: string, label: string]> = [
  ['Welcome screen', SETTING_IDS.appearance.introSplash, 'Welcome screen'],
  ['Interface scale', SETTING_IDS.appearance.uiScale, 'Interface scale'],
  ['Tool calls', SETTING_IDS.appearance.toolView, 'Tool calls'],
  ['Link previews', SETTING_IDS.appearance.embeds, 'Link previews'],
  ['reading width', SETTING_IDS.appearance.readingWidth, 'Reading width'],
  ['cramped sidebar', SETTING_IDS.appearance.sidebarStyle, 'Sidebar view'],
  ['artwork', SETTING_IDS.appearance.artwork, 'Background artwork']
]

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.unstubAllGlobals()
})

describe('the redesign’s settings in search', () => {
  it('finds every row by the name the redesigned pages print', () => {
    for (const [query, id, label] of REDESIGN_QUERIES) {
      expect(matchedIds(query), query).toContain(id)
      expect(target(id).label, query).toBe(label)
    }
  })

  it('finds the prompt pin row by sticky-message words in the redesign only', () => {
    for (const query of ['sticky', 'pin latest message', 'scroll']) {
      expect(matchedIds(query), query).toContain(SETTING_IDS.appearance.promptPin)
    }

    expect(target(SETTING_IDS.appearance.promptPin).label).toBe(appearanceAdvancedCopy('en').promptPin[0])
    expect(settingsSubpageForTarget('config:appearance', undefined, SETTING_IDS.appearance.promptPin)).toBe('general')

    $shellChoice.set(false)
    expect(matchedIds('sticky')).not.toContain(SETTING_IDS.appearance.promptPin)
  })

  it('finds Interface mode by either mode name, whichever mode is active', () => {
    for (const query of ['advanced', 'advanced mode', 'simple', 'simple mode', 'switch to simple mode']) {
      expect(matchedIds(query), query).toContain(SETTING_IDS.appearance.interfaceMode)
    }
  })

  it('finds Interface mode by a locale’s own mode names', () => {
    const t = TRANSLATIONS.zh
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

  it('routes Interface mode to window-layout for Classic deep links', () => {
    expect(settingsSubpageForTarget('config:appearance', undefined, SETTING_IDS.appearance.interfaceMode)).toBe(
      'window-layout'
    )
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
      ['Collapse thinking by default', SETTING_IDS.appearance.reasoningCollapsed]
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

  it('finds composer autopredict by its ghost-text names', () => {
    for (const query of ['autopredict', 'autocomplete', 'ghost text', 'predict', 'typeahead']) {
      expect(matchedIds(query), query).toContain(SETTING_IDS.appearance.composerAutopredict)
    }
  })

  it('names the overview’s text size the way the overview does', () => {
    expect(target(SETTING_IDS.appearance.chatTextScale).label).toBe(appearanceOverviewCopy('en').size)
  })

  it('keeps classic’s labels and leaves the redesign-only rows out of classic', () => {
    $shellChoice.set(false)

    expect(target(SETTING_IDS.appearance.introSplash).label).toBe(TRANSLATIONS.en.settings.appearance.introSplashTitle)
    expect(target(SETTING_IDS.appearance.uiScale).label).toBe(TRANSLATIONS.en.settings.appearance.uiScaleTitle)
    expect(target(SETTING_IDS.appearance.embeds).label).toBe(TRANSLATIONS.en.settings.appearance.embedsTitle)
    expect(target(SETTING_IDS.appearance.chatTextScale).label).toBe(
      TRANSLATIONS.en.settings.appearance.chatTextScaleTitle
    )
    expect(settingSearchTargets(TRANSLATIONS.en).map(row => row.id)).not.toContain(
      SETTING_IDS.appearance.readingWidth
    )
    expect(settingSearchTargets(TRANSLATIONS.en).map(row => row.id)).not.toContain(SETTING_IDS.appearance.artwork)
  })

  it('gives the redesign-only rows ids that route to their pages', () => {
    expect(SETTING_IDS.appearance.readingWidth).toBe('appearance.reading-width')
    expect(SETTING_IDS.appearance.artwork).toBe('appearance.artwork')
    expect(settingElementId(SETTING_IDS.appearance.readingWidth)).toBe('setting-field-appearance.reading-width')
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
    expect(row?.textContent).toContain(TRANSLATIONS.en.settings.appearance.composerAutopredictTitle)
  })

  it('lands a deep link on the reading-width row', async () => {
    renderPage('window-layout', '/settings?tab=config:appearance&page=window-layout&setting=appearance.reading-width')

    await waitFor(() => expect(byId(SETTING_IDS.appearance.readingWidth)).not.toBeNull())
  })

  it('opens Advanced for a row the disclosure holds', async () => {
    const { container } = renderPage(
      'general',
      '/settings?tab=config:appearance&page=general&setting=appearance.reading-width'
    )

    expect(container.querySelector('details')!.open).toBe(true)
    await waitFor(() => expect(byId(SETTING_IDS.appearance.readingWidth)).not.toBeNull())
  })

  it('leaves Advanced closed when the target is on the overview itself', () => {
    const { container } = renderPage(
      'general',
      '/settings?tab=config:appearance&page=general&setting=appearance.artwork'
    )

    expect(container.querySelector('details')!.open).toBe(false)
  })
})

describe('classic compatibility and live shell switching', () => {
  it('routes the classic redesign toggle to the top of Appearance', () => {
    $shellChoice.set(false)

    expect(settingDefinition('config:appearance', SETTING_IDS.appearance.simplifiedAgents)?.subpage).toBe('general')
    expect(settingSearchTargets(TRANSLATIONS.en, false, 'en').map(row => row.id)).toContain(
      SETTING_IDS.appearance.simplifiedAgents
    )
  })

  it('keeps "User Message Bubble" and localized classic labels searchable under portal', () => {
    const enTargets = settingSearchTargets(TRANSLATIONS.en, true, 'en')
    const bubble = enTargets.find(target => target.id === SETTING_IDS.appearance.userBubble)

    expect(bubble?.label).toBe('Message bubble transparency')
    expect(bubble && paletteMatches(bubble, 'User Message Bubble')).toBe(true)

    const deTargets = settingSearchTargets(TRANSLATIONS.de, true, 'de')
    const deSplash = deTargets.find(target => target.id === SETTING_IDS.appearance.introSplash)

    expect(deSplash && paletteMatches(deSplash, TRANSLATIONS.de.settings.appearance.introSplashTitle)).toBe(true)
  })

  it('switches labels and redesign-only availability via explicit portal flag without module reload', () => {
    const portalTargets = settingSearchTargets(TRANSLATIONS.en, true, 'en')
    const classicTargets = settingSearchTargets(TRANSLATIONS.en, false, 'en')

    expect(portalTargets.some(target => target.id === SETTING_IDS.appearance.readingWidth)).toBe(true)
    expect(classicTargets.some(target => target.id === SETTING_IDS.appearance.readingWidth)).toBe(false)
    expect(portalTargets.find(target => target.id === SETTING_IDS.appearance.introSplash)?.label).toBe('Welcome screen')
    expect(classicTargets.find(target => target.id === SETTING_IDS.appearance.introSplash)?.label).toBe(
      TRANSLATIONS.en.settings.appearance.introSplashTitle
    )
  })

  it('drops the rows the Portal no longer draws from its search', () => {
    const portalIds = settingSearchTargets(TRANSLATIONS.en, true, 'en').map(target => target.id)
    const classicIds = settingSearchTargets(TRANSLATIONS.en, false, 'en').map(target => target.id)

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
  const searchIds = (portal: boolean) => settingSearchTargets(TRANSLATIONS.en, portal, 'en').map(target => target.id)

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
