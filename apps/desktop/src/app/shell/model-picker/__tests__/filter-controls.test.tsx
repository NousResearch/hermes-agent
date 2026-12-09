import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import type { ModelOptionProvider } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { type RefObject, useRef, useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { modelPickerCopy } from '../copy'
import { ModelPickerFilterBar } from '../filter-controls'
import { DEFAULT_MODEL_PICKER_FILTER_STATE, type ModelPickerFilterState } from '../filter-state'

const copy = modelPickerCopy('en')
const twoProviders: ModelOptionProvider[] = [
  { models: ['gemini-3.1-pro'], name: 'Google', slug: 'google' },
  { models: ['openai/gpt-6'], name: 'OpenRouter', slug: 'openrouter' }
]

function Harness({
  initialState = DEFAULT_MODEL_PICKER_FILTER_STATE,
  providers = twoProviders
}: {
  initialState?: ModelPickerFilterState
  providers?: ModelOptionProvider[]
}) {
  const [state, setState] = useState<ModelPickerFilterState>(initialState)
  const searchRef = useRef<HTMLInputElement>(null)

  return (
    <div onKeyDown={Harness.outerKeyDown}>
      <ModelPickerFilterBar
        copy={copy}
        onFilterStateChange={setState}
        onSearchChange={() => {}}
        onSearchKeyDown={() => {}}
        pickerOpenId="picker-test"
        placeholder="Search models"
        providers={providers}
        search=""
        searchLabel="Search models"
        searchRef={searchRef as RefObject<HTMLInputElement | null>}
        state={state}
      />
    </div>
  )
}

Harness.outerKeyDown = vi.fn()

afterEach(() => {
  cleanup()
  Harness.outerKeyDown.mockClear()
})

describe('the portal model picker filter row', () => {
  it('puts the 40px Filter trigger beside the search field, never merged into it', () => {
    render(<Harness />)

    const search = screen.getByRole('textbox', { name: 'Search models' })
    const filter = screen.getByRole('button', { name: 'Filter' })
    const bar = filter.closest('[data-slot="model-picker-filter-bar"]')!

    expect(search.closest('[data-slot="dropdown-menu-search"]')).toBeTruthy()
    expect(bar).toBeTruthy()
    expect(bar.compareDocumentPosition(filter) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(search.compareDocumentPosition(filter) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('hides All providers when one provider is connected but keeps Filter beside search', () => {
    render(<Harness providers={[{ models: ['solo'], name: 'Solo', slug: 'solo' }]} />)

    expect(screen.getByRole('textbox', { name: 'Search models' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Filter' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'All providers' })).toBeNull()
  })

  it('opens on click and keyboard activation, and exposes the exact Figma sections', () => {
    render(<Harness />)

    const filter = screen.getByRole('button', { name: 'Filter' })

    fireEvent.click(filter, { detail: 1 })
    expect(filter.getAttribute('aria-expanded')).toBe('true')

    const menu = screen.getByRole('dialog', { name: 'Filter models' })

    expect(menu.closest('[data-model-picker-portal="true"]')?.getAttribute('style')).toContain('pointer-events: auto')
    expect(within(menu).getByText('Show')).toBeTruthy()
    expect(within(menu).getByText('Sort by')).toBeTruthy()
    expect(within(menu).getByText('Best for')).toBeTruthy()
    expect(within(menu).getByRole('checkbox', { name: 'Favorites only' }).className).toContain('mp-option-checkbox')
    expect(
      within(menu).getByRole('radio', { name: 'Alphabetical order' }).querySelector('.mp-option-check-icon')
    ).toBeTruthy()
    expect(within(menu).getByRole('radio', { name: 'Most recently used' })).toBeTruthy()
    expect(within(menu).getByRole('radio', { name: 'Alphabetical order' }).getAttribute('aria-checked')).toBe('true')
    expect(within(menu).getByRole('radio', { name: 'Coding tasks' })).toBeTruthy()
    expect(within(menu).getByRole('radio', { name: 'Everyday tasks' })).toBeTruthy()

    fireEvent.keyDown(filter, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: 'Filter models' })).toBeNull()
    expect(filter.ownerDocument.activeElement).toBe(filter)

    fireEvent.click(filter, { detail: 0 })
    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()
  })

  it('persists the applied task filter after the menu closes and clears it at the default state', () => {
    render(<Harness />)

    const filter = screen.getByRole('button', { name: 'Filter' })

    fireEvent.click(filter)
    fireEvent.click(screen.getByRole('checkbox', { name: 'Favorites only' }))

    expect(filter.getAttribute('data-applied')).toBe('true')

    fireEvent.keyDown(screen.getByRole('dialog', { name: 'Filter models' }), { key: 'Escape' })

    expect(screen.queryByRole('dialog', { name: 'Filter models' })).toBeNull()
    expect(filter.getAttribute('data-applied')).toBe('true')

    fireEvent.click(filter)
    fireEvent.click(screen.getByRole('checkbox', { name: 'Favorites only' }))

    expect(filter.getAttribute('data-applied')).toBe('false')
    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()
  })

  it('treats the four sort choices as one mutually exclusive group and never selects a model', () => {
    render(<Harness />)

    const filter = screen.getByRole('button', { name: 'Filter' })

    fireEvent.click(filter)
    fireEvent.click(screen.getByRole('radio', { name: 'Coding tasks' }))

    expect(screen.getByRole('radio', { name: 'Coding tasks' }).getAttribute('aria-checked')).toBe('true')
    expect(screen.getByRole('radio', { name: 'Alphabetical order' }).getAttribute('aria-checked')).toBe('false')
    expect(filter.getAttribute('data-applied')).toBe('true')

    fireEvent.click(screen.getByRole('radio', { name: 'Alphabetical order' }))

    expect(filter.getAttribute('data-applied')).toBe('false')
    // The picker/filter stays open; only a model row can commit a model.
    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()
  })

  it('applies one provider immediately while leaving the task filter and picker untouched', () => {
    render(<Harness />)

    const providerTrigger = screen.getByRole('button', { name: 'All providers' })

    fireEvent.click(providerTrigger)

    const providerMenu = screen.getByRole('menu', { name: 'Choose a provider' })

    expect(providerMenu.closest('[data-model-picker-portal="true"]')).toBeTruthy()
    expect(providerMenu.getAttribute('aria-modal')).toBeNull()
    expect(providerTrigger.getAttribute('aria-haspopup')).toBe('menu')

    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Google' }))

    expect(screen.getByRole('button', { name: 'Google' }).getAttribute('data-applied')).toBe('true')
    expect(screen.getByRole('button', { name: 'Filter' }).getAttribute('data-applied')).toBe('false')
    expect(screen.queryByRole('menu', { name: 'Choose a provider' })).toBeNull()

    expect(Harness.outerKeyDown).not.toHaveBeenCalled()
  })

  it('resets only the provider scope from All providers', () => {
    render(<Harness />)

    fireEvent.click(screen.getByRole('button', { name: 'All providers' }))
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'OpenRouter' }))
    fireEvent.click(screen.getByRole('button', { name: 'OpenRouter' }))
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'All providers' }))

    expect(screen.getByRole('button', { name: 'All providers' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'All providers' }).getAttribute('data-applied')).toBe('false')
  })

  it('Escape and outside clicks close only the child menu, never the picker', () => {
    render(<Harness />)

    const filter = screen.getByRole('button', { name: 'Filter' })

    fireEvent.click(filter)
    fireEvent.keyDown(screen.getByRole('dialog', { name: 'Filter models' }), { key: 'Escape' })

    expect(screen.queryByRole('dialog', { name: 'Filter models' })).toBeNull()
    expect(filter.isConnected).toBe(true)
    expect(Harness.outerKeyDown).not.toHaveBeenCalled()

    fireEvent.click(filter)
    fireEvent.pointerDown(filter.ownerDocument.body)

    expect(screen.queryByRole('dialog', { name: 'Filter models' })).toBeNull()
    expect(filter.isConnected).toBe(true)
  })

  it('keeps Filter and Provider mutually exclusive', () => {
    render(<Harness />)

    const providerTrigger = screen.getByRole('button', { name: 'All providers' })
    const filterTrigger = screen.getByRole('button', { name: 'Filter' })

    fireEvent.click(providerTrigger)
    expect(screen.getByRole('menu', { name: 'Choose a provider' })).toBeTruthy()

    fireEvent.click(filterTrigger)

    expect(screen.queryByRole('menu', { name: 'Choose a provider' })).toBeNull()
    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()

    fireEvent.keyDown(screen.getByRole('dialog', { name: 'Filter models' }), { key: 'Escape' })

    expect(screen.queryByRole('dialog', { name: 'Filter models' })).toBeNull()
    expect(Harness.outerKeyDown).not.toHaveBeenCalled()
  })

  it('closes only the portalled provider menu on Escape and restores its trigger', () => {
    render(<Harness />)

    const trigger = screen.getByRole('button', { name: 'All providers' })

    fireEvent.click(trigger)
    fireEvent.keyDown(screen.getByRole('menu', { name: 'Choose a provider' }), { key: 'Escape' })

    expect(screen.queryByRole('menu', { name: 'Choose a provider' })).toBeNull()
    expect(trigger.ownerDocument.activeElement).toBe(trigger)
    expect(Harness.outerKeyDown).not.toHaveBeenCalled()
  })

  it('keeps Arrow keys inside a child menu so the parent roving focus cannot reach model rows', () => {
    render(<Harness />)

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))
    fireEvent.keyDown(screen.getByRole('dialog', { name: 'Filter models' }), { key: 'ArrowDown' })

    expect(Harness.outerKeyDown).not.toHaveBeenCalled()
  })

  it('keeps the filter menu open while the benchmark help is explored and escaped', () => {
    render(<Harness />)

    fireEvent.click(screen.getByRole('button', { name: 'Filter' }))
    fireEvent.focus(screen.getByRole('button', { name: 'About task rankings' }))

    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    fireEvent.keyDown(screen.getByRole('dialog', { name: 'About task rankings' }), { key: 'Escape' })

    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()
    expect(screen.getByRole('dialog', { name: 'Filter models' })).toBeTruthy()
  })

  it('renders a real 16px Lucide Search SVG before the input while preserving its accessible name', () => {
    render(<Harness />)

    const searchInput = screen.getByRole('textbox', { name: 'Search models' })
    const searchBox = searchInput.closest('.mp-search')!
    const icon = searchBox.querySelector('svg.mp-search-icon')

    expect(icon).toBeTruthy()
    expect(icon?.getAttribute('aria-hidden')).toBe('true')
    expect(icon?.getAttribute('width')).toBe('16')
    expect(icon?.getAttribute('height')).toBe('16')
    expect(icon!.compareDocumentPosition(searchInput) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('keeps Search, Filter, and All providers at equal 40px/44px heights and 8px control radius in CSS', () => {
    const css = readFileSync(resolve(__dirname, '../model-picker-filters.css'), 'utf8')

    expect(css).toContain('height: 2.5rem;')
    expect(css).not.toContain('height: 30px;')
    expect(css).toContain('border-radius: var(--mp-radius-control);')
    expect(css).toMatch(/@media \(pointer: coarse\)[\s\S]*height: var\(--portal-touch-target\);/)
    expect(css).toContain('@container model-picker (max-width: 360px)')
  })

  it('switches to compact <=360px mode with hidden Filter text, accessible Filter models name, Search placeholder, and Providers label', () => {
    const rectSpy = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 40,
      height: 40,
      left: 0,
      right: 358,
      toJSON: () => ({}),
      top: 0,
      width: 358,
      x: 0,
      y: 0
    })

    try {
      const { unmount } = render(
        <Harness initialState={{ ...DEFAULT_MODEL_PICKER_FILTER_STATE, favoritesOnly: true }} />
      )

      const bar = screen
        .getByRole('textbox', { name: 'Search models' })
        .closest('[data-slot="model-picker-filter-bar"]')!
      const searchInput = screen.getByRole('textbox', { name: 'Search models' }) as HTMLInputElement
      const filterButton = screen.getByRole('button', { name: 'Filter models' })
      const providerButton = screen.getByRole('button', { name: 'All providers' })

      expect(bar.getAttribute('data-compact')).toBe('true')
      expect(searchInput.placeholder).toBe('Search')
      expect(filterButton.getAttribute('data-applied')).toBe('true')
      expect(filterButton.querySelector('svg')).toBeTruthy()
      expect(filterButton.querySelector('.mp-filter-label')?.textContent).toBe('Filter')
      expect(providerButton.querySelector('.mp-provider-label')?.textContent).toBe('Providers')
      expect(providerButton.querySelector('.mp-provider-caret')?.getAttribute('width')).toBe('12')

      fireEvent.click(providerButton)
      fireEvent.click(screen.getByRole('menuitemradio', { name: 'OpenRouter' }))
      expect(screen.getByRole('button', { name: 'OpenRouter' }).querySelector('.mp-provider-label')?.textContent).toBe(
        'OpenRouter'
      )

      unmount()

      // Single-provider catalogs still omit the provider trigger in compact mode.
      render(<Harness providers={[{ models: ['solo'], name: 'Solo', slug: 'solo' }]} />)
      expect(screen.queryByRole('button', { name: 'All providers' })).toBeNull()
      expect(screen.getByRole('button', { name: 'Filter models' })).toBeTruthy()
    } finally {
      rectSpy.mockRestore()
    }
  })

  it('measures content-box inline size so 361-370px border-box matches @container (max-width: 360px) and keeps Filter accessible', () => {
    let observedCallback: ResizeObserverCallback | null = null
    const OriginalResizeObserver = globalThis.ResizeObserver

    class MockResizeObserver {
      constructor(callback: ResizeObserverCallback) {
        observedCallback = callback
      }
      disconnect = vi.fn()
      observe = vi.fn()
      unobserve = vi.fn()
    }

    vi.stubGlobal('ResizeObserver', MockResizeObserver)

    try {
      render(<Harness />)

      // 368px border-box minus 10px container border+padding = 358px content-box (<= 360px).
      act(() => {
        observedCallback?.(
          [
            {
              borderBoxSize: [{ blockSize: 40, inlineSize: 368 }],
              contentBoxSize: [{ blockSize: 40, inlineSize: 358 }],
              contentRect: { width: 358 }
            } as unknown as ResizeObserverEntry
          ],
          {} as ResizeObserver
        )
      })

      const bar = screen
        .getByRole('textbox', { name: 'Search models' })
        .closest('[data-slot="model-picker-filter-bar"]')!
      const searchInput = screen.getByRole('textbox', { name: 'Search models' }) as HTMLInputElement
      const filterButton = screen.getByRole('button', { name: 'Filter models' })
      const providerButton = screen.getByRole('button', { name: 'All providers' })

      expect(bar.getAttribute('data-compact')).toBe('true')
      expect(searchInput.placeholder).toBe('Search')
      expect(filterButton.getAttribute('aria-label')).toBe('Filter models')
      expect(providerButton.querySelector('.mp-provider-label')?.textContent).toBe('Providers')

      // Above 360px content-box, full desktop labels and placeholders restore.
      act(() => {
        observedCallback?.(
          [
            {
              borderBoxSize: [{ blockSize: 40, inlineSize: 371 }],
              contentBoxSize: [{ blockSize: 40, inlineSize: 361 }],
              contentRect: { width: 361 }
            } as unknown as ResizeObserverEntry
          ],
          {} as ResizeObserver
        )
      })

      expect(bar.getAttribute('data-compact')).toBeNull()
      expect(searchInput.placeholder).toBe('Search models')
      expect(screen.getByRole('button', { name: 'Filter' })).toBeTruthy()
      expect(providerButton.querySelector('.mp-provider-label')?.textContent).toBe('All providers')
    } finally {
      vi.stubGlobal('ResizeObserver', OriginalResizeObserver)
    }
  })

  it('converts zoomed screen pixels to layout pixels under Webapp CSS zoom when computing compact mode', () => {
    const previousScale = window.document.documentElement.style.getPropertyValue('--browser-ui-scale')
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.5')

    // 510 screen px / 1.5 zoom = 340 layout CSS px (<= 360px).
    const rectSpy = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 60,
      height: 60,
      left: 0,
      right: 510,
      toJSON: () => ({}),
      top: 0,
      width: 510,
      x: 0,
      y: 0
    })

    try {
      render(<Harness />)

      const bar = screen
        .getByRole('textbox', { name: 'Search models' })
        .closest('[data-slot="model-picker-filter-bar"]')!

      expect(bar.getAttribute('data-compact')).toBe('true')
      expect(screen.getByRole('button', { name: 'Filter models' })).toBeTruthy()
      expect((screen.getByRole('textbox', { name: 'Search models' }) as HTMLInputElement).placeholder).toBe('Search')
    } finally {
      rectSpy.mockRestore()
      if (previousScale) {
        window.document.documentElement.style.setProperty('--browser-ui-scale', previousScale)
      } else {
        window.document.documentElement.style.removeProperty('--browser-ui-scale')
      }
    }
  })
})
