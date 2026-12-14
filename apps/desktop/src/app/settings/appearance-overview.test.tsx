// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $chatTextScale, CHAT_TEXT_SCALE_PRESETS, setChatTextScale } from '@/store/chat-text-scale'
import { $portalGrainShown, setPortalGrainShown } from '@/store/portal-grain'
import { $portalSidebarStyle, setPortalSidebarStyle } from '@/store/portal-sidebar-style'
import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { AppearanceOverview } from './appearance-overview'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const STORAGE_KEY = 'hermes.desktop.chat-text-scale.v1'
const CSS = readFileSync(resolve(process.cwd(), 'src/app/settings/appearance-overview.css'), 'utf8')
const initialScale = $chatTextScale.get()
const initialChoice = $shellChoice.get()

beforeEach(() => {
  $shellChoice.set(true)
  setChatTextScale(110)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
})

afterEach(() => {
  cleanup()
  setChatTextScale(initialScale)
  $shellChoice.set(initialChoice)
})

function renderOverview() {
  return render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient()}>
        <ThemeProvider>
          <AppearanceOverview
            advanced={<div>Advanced</div>}
            search={{ isSearching: false, query: '', results: [], setQuery: vi.fn() }}
          />
        </ThemeProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

function segment(row: HTMLElement, value: number): HTMLElement {
  return within(row).getByRole('button', { name: `${value}%` })
}

describe('Appearance overview text size', () => {
  it('renders every Classic preset and applies each through the shared store', () => {
    const { container } = renderOverview()
    const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.chatTextScale))!

    expect(within(row).getAllByRole('button').map(button => button.textContent)).toEqual([
      '90%',
      '100%',
      '110%',
      '125%',
      '150%',
      '175%'
    ])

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

describe('Appearance overview background grain', () => {
  afterEach(() => setPortalGrainShown(true))

  it('turns the grain off and back on from its switch, and remembers the choice', () => {
    const view = renderOverview()
    const row = view.container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.grain))!
    const toggle = within(row).getByRole('switch', { name: 'Background grain' })

    expect(toggle.getAttribute('aria-checked')).toBe('true')

    fireEvent.click(toggle)
    expect($portalGrainShown.get()).toBe(false)
    expect(localStorage.getItem('hermes.desktop.portalGrain.v1')).toBe('off')
    expect(toggle.getAttribute('aria-checked')).toBe('false')

    fireEvent.click(toggle)
    expect($portalGrainShown.get()).toBe(true)
    expect(localStorage.getItem('hermes.desktop.portalGrain.v1')).toBeNull()
  })
})
