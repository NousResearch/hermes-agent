// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $backdrop, setBackdrop } from '@/store/backdrop'
import { $chatTextScale, CHAT_TEXT_SCALE_PRESETS, setChatTextScale } from '@/store/chat-text-scale'
import { $composerAutopredict, setComposerAutopredict } from '@/store/composer-autopredict'
import { $edgeHoverReveal, setEdgeHoverReveal } from '@/store/edge-hover-reveal'
import { $portalSidebarStyle, setPortalSidebarStyle } from '@/store/portal-sidebar-style'
import { $shellChoice } from '@/store/shell-variant'
import { type ThemeContextValue, ThemeProvider, useTheme } from '@/themes/context'

import { appearanceAdvancedCopy } from './appearance-advanced-copy'
import { AppearanceOverview } from './appearance-overview'
import { appearanceOverviewCopy } from './appearance-overview-copy'
import { appearanceSearchEntries } from './appearance-search'
import { AppearanceAdvancedSettings } from './appearance-settings'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const STORAGE_KEY = 'hermes.desktop.chat-text-scale.v1'
const CSS = readFileSync(resolve(process.cwd(), 'src/app/settings/appearance-overview.css'), 'utf8')
const initialScale = $chatTextScale.get()
const initialChoice = $shellChoice.get()
const initialEdgeHoverReveal = $edgeHoverReveal.get()
const initialComposerAutopredict = $composerAutopredict.get()
const initialBackdrop = $backdrop.get()

beforeEach(() => {
  $shellChoice.set(true)
  setChatTextScale(110)
  setEdgeHoverReveal(true)
  setComposerAutopredict(true)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
})

afterEach(() => {
  cleanup()
  setChatTextScale(initialScale)
  $shellChoice.set(initialChoice)
  setEdgeHoverReveal(initialEdgeHoverReveal)
  setComposerAutopredict(initialComposerAutopredict)
  setBackdrop(initialBackdrop)
})

function renderOverview(route = '/settings?tab=config:appearance') {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <QueryClientProvider client={new QueryClient()}>
        <ThemeProvider>
          <AppearanceOverview
            advanced={<AppearanceAdvancedSettings />}
            search={{ isSearching: false, query: '', results: [], setQuery: () => undefined }}
          />
        </ThemeProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

function segment(row: HTMLElement, value: number): HTMLElement {
  return within(row).getByRole('button', { name: `${value}%` })
}

describe('Appearance overview edge-hover reveal', () => {
  it('renders the Switch on and persists turning it off', () => {
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.edgeHoverReveal))!
    const toggle = within(row).getByRole('switch')

    expect(toggle.getAttribute('aria-checked')).toBe('true')
    expect($edgeHoverReveal.get()).toBe(true)

    fireEvent.click(toggle)

    expect($edgeHoverReveal.get()).toBe(false)
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(localStorage.getItem('hermes.desktop.edgeHoverReveal.v1')).toBe('false')
  })
})

describe('Appearance overview composer autopredict', () => {
  it('renders the Switch on and persists turning it off', () => {
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.composerAutopredict))!
    const toggle = within(row).getByRole('switch')

    expect(toggle.getAttribute('aria-checked')).toBe('true')
    expect($composerAutopredict.get()).toBe(true)

    fireEvent.click(toggle)

    expect($composerAutopredict.get()).toBe(false)
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(localStorage.getItem('hermes.desktop.composerAutopredict.v1')).toBe('false')

    fireEvent.click(toggle)

    expect($composerAutopredict.get()).toBe(true)
    expect(localStorage.getItem('hermes.desktop.composerAutopredict.v1')).toBe('true')
  })
})

describe('Appearance overview flattened settings', () => {
  it('shows Text, Chat, Layout and this-device groups and their controls on first render', () => {
    const { container } = renderOverview()
    const { groups } = appearanceAdvancedCopy('en')

    // Nothing folds the settings away: every group is a sibling section of the overview.
    expect(container.querySelector('details')).toBeNull()

    for (const title of [groups.text, groups.chat, groups.layout, groups.device]) {
      expect(screen.getByRole('heading', { level: 3, name: title })).toBeTruthy()
    }

    const ids = SETTING_IDS.appearance

    for (const id of [
      ids.uiScale,
      ids.chatFont,
      ids.textDirection,
      ids.toolView,
      ids.hideCodeDiffs,
      ids.reasoningCollapsed,
      ids.embeds,
      ids.userBubble,
      ids.sessionDensity,
      ids.readingWidth,
      ids.hideThreadTimeline,
      ids.modelPricing,
      ids.introSplash,
      ids.terminalFont,
      ids.backdrop,
      ids.fileBrowser,
      ids.composerPopout,
      ids.resumeLastSession,
      ids.pet
    ]) {
      expect(container.ownerDocument.getElementById(settingElementId(id)), id).not.toBeNull()
    }
  })

  it('lands every searchable appearance row on the page', () => {
    const { container } = renderOverview()

    for (const entry of appearanceSearchEntries(en, 'en', true)) {
      expect(
        container.ownerDocument.getElementById(settingElementId(entry.target.setting!)),
        entry.label
      ).not.toBeNull()
    }
  })

  it('takes an advanced row control on first render without opening anything', () => {
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.backdrop))!
    const toggle = within(row).getByRole('switch')

    expect($backdrop.get()).toBe(initialBackdrop)
    fireEvent.click(toggle)
    expect($backdrop.get()).toBe(!initialBackdrop)
  })

  it('highlights a deep-linked advanced row in place, with no disclosure to open', async () => {
    const { container } = renderOverview('/settings?tab=config:appearance&setting=appearance.reading-width')
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.readingWidth))!

    expect(container.querySelector('details')).toBeNull()
    await waitFor(() => expect(row.classList.contains('setting-field-highlight')).toBe(true))
  })
})

describe('Appearance overview text size', () => {
  it('renders every Classic preset and applies each through the shared store', () => {
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.chatTextScale))!

    expect(
      within(row)
        .getAllByRole('button')
        .map(button => button.textContent)
    ).toEqual(['90%', '100%', '110%', '125%', '150%', '175%'])

    for (const value of CHAT_TEXT_SCALE_PRESETS) {
      fireEvent.click(segment(row, value))

      expect($chatTextScale.get()).toBe(value)
      expect(segment(row, value).getAttribute('aria-pressed')).toBe('true')
      expect(localStorage.getItem(STORAGE_KEY)).toBe(value === 110 ? null : String(value))
    }
  })

  it.each([150, 175, 90])('selects the matching segment for a saved %i%% scale', value => {
    setChatTextScale(value)
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.chatTextScale))!

    for (const preset of CHAT_TEXT_SCALE_PRESETS) {
      expect(segment(row, preset).getAttribute('aria-pressed')).toBe(String(preset === value))
    }
  })

  it('wraps the six presets when the row is narrower than one strip', () => {
    // jsdom has no layout: pin the narrow-width fallback that keeps the six segments inside the row.
    expect(CSS).toMatch(/@container \(max-width: 26rem\) \{[\s\S]*?\.appearance-text-size-control/)
    expect(CSS).toMatch(/\.appearance-text-size-control \{[\s\S]*?grid-auto-flow: row/)
    expect(CSS).toMatch(/grid-template-columns: repeat\(3, minmax\(0, 1fr\)\)/)
    expect(CSS).toMatch(/\.appearance-text-size-control \{[\s\S]*?inline-size: 100%/)
  })

  it('keeps the text-size row stacked until the label and the six-preset strip both fit', () => {
    expect(CSS).toMatch(/@container \(max-width: 36rem\) \{[\s\S]*?\.appearance-text-size-row/)
    expect(CSS).toMatch(/\.appearance-text-size-row[\s\S]*?grid-template-columns: minmax\(0, 1fr\)/)
    expect(CSS).toMatch(/\.appearance-text-size-row[\s\S]*?justify-self: stretch/)
  })
})

describe('Appearance overview sidebar view', () => {
  afterEach(() => setPortalSidebarStyle('cards'))

  it('picks the sidebar look from its pictures, and the line under the title follows the one pointed at', () => {
    const view = renderOverview()
    const row = view.container.querySelector<HTMLElement>(
      `[id="${settingElementId(SETTING_IDS.appearance.sidebarStyle)}"]`
    )!
    const line = (text: string) => within(row).queryByText(text)

    expect(within(row).getByRole('radio', { name: 'Default' })).toHaveProperty('checked', true)
    expect(line('Spacious cards, best if you run a few agents on one device.')).not.toBeNull()

    fireEvent.click(within(row).getByRole('radio', { name: 'Compact' }))
    expect($portalSidebarStyle.get()).toBe('slim')

    const extra = within(row).getByText('Extra compact').closest('label')!
    fireEvent.pointerEnter(extra)
    expect(line('Maximum density to fit as many chats on screen as possible.')).not.toBeNull()

    fireEvent.pointerLeave(extra.parentElement!)
    expect(line('Slimmer rows that still leave comfortable breathing room.')).not.toBeNull()

    fireEvent.click(within(row).getByRole('radio', { name: 'Extra compact' }))
    expect($portalSidebarStyle.get()).toBe('rows')
  })
})

describe('Appearance overview artwork on a custom skin', () => {
  let theme: ThemeContextValue | null = null

  afterEach(() => {
    act(() => theme?.setTheme('portal'))
    theme = null
  })

  it('keeps the artwork picker and toggle disabled, then re-enables both when Portal returns', () => {
    function Harness() {
      theme = useTheme()

      return (
        <AppearanceOverview
          advanced={<div>Advanced</div>}
          search={{ isSearching: false, query: '', results: [], setQuery: vi.fn() }}
        />
      )
    }

    const { container } = render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient()}>
          <ThemeProvider>
            <Harness />
          </ThemeProvider>
        </QueryClientProvider>
      </MemoryRouter>
    )
    const copy = appearanceOverviewCopy('en')

    act(() => theme?.setTheme('noir'))

    const gallery = container.querySelector<HTMLFieldSetElement>('.discovery-artworks')!
    const radios = Array.from(gallery.querySelectorAll<HTMLInputElement>('input[type="radio"]'))
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.artwork))!
    const artworkSwitch = within(row).getByRole('switch', { name: copy.artwork }) as HTMLButtonElement

    expect(theme?.themeName).toBe('noir')
    expect(gallery.disabled).toBe(true)
    expect(radios.length).toBeGreaterThan(0)
    expect(radios.every(radio => radio.disabled)).toBe(true)
    expect(artworkSwitch.disabled).toBe(true)
    expect(within(row).getByText(copy.artworkDisabledNote)).not.toBeNull()

    const switches = within(container).getAllByRole('button', { name: copy.switchToPortal })

    expect(switches).toHaveLength(2)
    fireEvent.click(switches[0])

    expect(theme?.themeName).toBe('portal')
    expect(gallery.disabled).toBe(false)
    expect(radios.every(radio => !radio.disabled)).toBe(true)
    expect(artworkSwitch.disabled).toBe(false)
  })
})
