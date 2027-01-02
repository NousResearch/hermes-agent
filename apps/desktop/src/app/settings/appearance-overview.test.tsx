// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { composerTextEntryProps } from '@/app/chat/composer/touch-text-entry'
import { en } from '@/i18n/en'
import { $backdrop, setBackdrop } from '@/store/backdrop'
import { $chatTextScale, CHAT_TEXT_SCALE_PRESETS, setChatTextScale } from '@/store/chat-text-scale'
import { $composerAutopredict, setComposerAutopredict } from '@/store/composer-autopredict'
import { $composerSpellcheck } from '@/store/composer-spellcheck'
import { $edgeHoverReveal, setEdgeHoverReveal } from '@/store/edge-hover-reveal'
import { $portalSidebarStyle, setPortalSidebarStyle } from '@/store/portal-sidebar-style'
import { $shellChoice } from '@/store/shell-variant'
import { type ThemeContextValue, ThemeProvider, useTheme } from '@/themes/context'

import { AppearanceOverview } from './appearance-overview'
import { appearanceOverviewCopy } from './appearance-overview-copy'
import { appearanceSearchEntries } from './appearance-search'
import { AppearanceAdvancedSettings } from './appearance-settings'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const STORAGE_KEY = 'hermes.desktop.chat-text-scale.v1'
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

describe('Appearance overview composer spellcheck', () => {
  it('renders the Switch off, and turning it on only marks words', () => {
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.composerSpellcheck))!
    const toggle = within(row).getByRole('switch')
    const platform = vi.spyOn(navigator, 'platform', 'get').mockReturnValue('MacIntel')

    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(composerTextEntryProps(false, $composerSpellcheck.get()).spellCheck).toBe(false)

    fireEvent.click(toggle)

    expect(toggle.getAttribute('aria-checked')).toBe('true')
    // macOS substitutes smart quotes and dashes when both gates are open.
    expect(composerTextEntryProps(false, $composerSpellcheck.get())).toEqual({
      autoCapitalize: 'off',
      autoCorrect: 'off',
      spellCheck: true
    })

    fireEvent.click(toggle)
    platform.mockRestore()
  })
})

describe('Appearance overview flattened settings', () => {
  it('lands every searchable appearance row on the page', () => {
    const { container } = renderOverview()

    for (const entry of appearanceSearchEntries(en, 'en', true)) {
      expect(container.ownerDocument.getElementById(settingElementId(entry.target.setting!)), entry.label).not.toBeNull()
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
})

describe('Appearance overview text size', () => {
  it('renders every Classic preset and applies each through the shared store', () => {
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.chatTextScale))!

    for (const value of CHAT_TEXT_SCALE_PRESETS) {
      fireEvent.click(segment(row, value))

      expect($chatTextScale.get()).toBe(value)
      expect(segment(row, value).getAttribute('aria-pressed')).toBe('true')
      expect(localStorage.getItem(STORAGE_KEY)).toBe(value === 110 ? null : String(value))
    }
  })

  it('selects only the matching segment for a saved scale', () => {
    const value = 150
    setChatTextScale(value)
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.chatTextScale))!

    for (const preset of CHAT_TEXT_SCALE_PRESETS) {
      expect(segment(row, preset).getAttribute('aria-pressed')).toBe(String(preset === value))
    }
  })
})

describe('Appearance overview sidebar view', () => {
  afterEach(() => setPortalSidebarStyle('cards'))

  it('picks the sidebar look from its pictures, and the line under the title follows the one pointed at', () => {
    const view = renderOverview()
    const row = view.container.querySelector<HTMLElement>(`[id="${settingElementId(SETTING_IDS.appearance.sidebarStyle)}"]`)!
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
