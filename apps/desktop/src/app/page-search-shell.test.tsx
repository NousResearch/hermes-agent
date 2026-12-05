import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis } from '@/test/jsdom'

import { PageSearchShell, PageStickyControls } from './page-search-shell'

// A tapped tab scrolls itself into view; jsdom has no scrollIntoView.
stubMenuDomApis()

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.unstubAllGlobals()
})

function Page() {
  const [query, setQuery] = useState('')
  const [tab, setTab] = useState('skills')

  return (
    <PageSearchShell
      activeTab={tab}
      onSearchChange={setQuery}
      onTabChange={setTab}
      pageTitle="Capabilities"
      searchPlaceholder="Search capabilities"
      searchValue={query}
      tabs={[
        { id: 'skills', label: 'Skills' },
        { id: 'plugins', label: 'Plugins' }
      ]}
    >
      <output>{`${tab}: ${query}`}</output>
    </PageSearchShell>
  )
}

it('drops the trailing action to its own right-aligned row on narrow screens only', () => {
  $shellChoice.set(false)
  render(
    <PageSearchShell
      activeTab="skills"
      onTabChange={vi.fn()}
      searchHidden
      searchTrailingAction={<span>profile-scope</span>}
      tabs={[
        { id: 'skills', label: 'Skills' },
        { id: 'plugins', label: 'Plugins' }
      ]}
      tabsAlign="start"
    >
      <div>body</div>
    </PageSearchShell>
  )
  const trailing = screen.getByText('profile-scope').parentElement as HTMLElement
  const header = trailing.parentElement as HTMLElement
  expect(header.className).toContain('grid-cols-[minmax(0,1fr)_auto_auto]')
  expect(header.className).toContain('max-md:grid-cols-1')
  expect(trailing.className).toContain('max-md:col-start-1')
  expect(trailing.className).toContain('max-md:row-start-2')
  expect(trailing.className).toContain('justify-end')
})

it('keeps search and tab selection when switching between V2 and classic headers', () => {
  $shellChoice.set(true)
  render(<Page />)
  expect(screen.getByRole('heading', { level: 1, name: 'Capabilities' })).toBeTruthy()
  fireEvent.change(screen.getByPlaceholderText('Search capabilities'), { target: { value: 'calendar' } })
  fireEvent.click(screen.getByRole('tab', { name: 'Plugins' }))
  expect(screen.getByRole('status').textContent).toBe('plugins: calendar')

  act(() => $shellChoice.set(false))
  expect(screen.queryByRole('heading')).toBeNull()
  expect(screen.getByRole('status').textContent).toBe('plugins: calendar')
  expect(screen.getByPlaceholderText<HTMLInputElement>('Search capabilities').value).toBe('calendar')
})

it('keeps embedded surfaces compact and names an empty full-page destination', () => {
  $shellChoice.set(true)
  const { rerender } = render(<PageSearchShell searchHidden>Embedded capabilities</PageSearchShell>)
  expect(screen.queryByRole('heading')).toBeNull()
  rerender(
    <PageSearchShell pageTitle="Library" searchHidden>
      No artifacts
    </PageSearchShell>
  )
  expect(screen.getByRole('heading', { level: 1, name: 'Library' })).toBeTruthy()
  expect(screen.getByText('No artifacts')).toBeTruthy()
})

it('returns focus to a V2 page action after closing its task dialog', async () => {
  function SettingsPage() {
    const [open, setOpen] = useState(false)

    return (
      <PageSearchShell pageTitle="Capabilities" searchHidden>
        <button onClick={() => setOpen(true)}>Configure</button>
        <Dialog onOpenChange={setOpen} open={open}>
          <DialogContent>
            <DialogTitle>Configure capability</DialogTitle>
            <input aria-label="Name" autoFocus />
          </DialogContent>
        </Dialog>
      </PageSearchShell>
    )
  }

  $shellChoice.set(true)
  render(<SettingsPage />)
  const opener = screen.getByRole('button', { name: 'Configure' })
  opener.focus()
  fireEvent.click(opener)
  expect(document.activeElement).toBe(screen.getByRole('textbox'))
  fireEvent.keyDown(document.activeElement!, { key: 'Escape' })
  await waitFor(() => expect(document.activeElement).toBe(opener))
})

it('scrolls the H1 with the page and pins the tabs and search in one slim bar', () => {
  $shellChoice.set(true)
  const { container } = render(<Page />)
  const scroll = container.querySelector('[data-slot="page-scroll"]')!
  const header = container.querySelector('.page-header')!
  const body = container.querySelector('.page-search-body')!
  const bar = container.querySelector('[data-slot="page-sticky-bar"]')!

  // One scroller holds the title block and the page body; nothing locks the heading above it.
  expect(scroll.contains(header)).toBe(true)
  expect(scroll.contains(body)).toBe(true)
  expect(header.querySelector('[role="tablist"]')).toBeNull()

  // The tabs and search sit together in the pinned bar, not in the header.
  expect(bar.contains(screen.getByRole('tablist'))).toBe(true)
  expect(bar.contains(screen.getByPlaceholderText('Search capabilities'))).toBe(true)
  expect(bar.querySelector('[data-slot="page-header-sentinel"]')).toBeNull()
  expect(screen.getByRole('status').closest('.page-search-body')).toBe(body)
})

it('pins the tab bar fill once the sentinel leaves the scroller top without repeating the page name', () => {
  let observer: { emit: (isIntersecting: boolean) => void } | null = null

  class Observer {
    private readonly callback: IntersectionObserverCallback

    constructor(callback: IntersectionObserverCallback) {
      this.callback = callback
      observer = this
    }

    observe() {}
    unobserve() {}
    disconnect() {}
    takeRecords() {
      return []
    }
    emit(isIntersecting: boolean) {
      this.callback([{ isIntersecting } as IntersectionObserverEntry], this as unknown as IntersectionObserver)
    }
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  $shellChoice.set(true)
  render(<Page />)
  const bar = () => document.querySelector<HTMLElement>('[data-slot="page-sticky-bar"]')!

  expect(bar().getAttribute('data-pinned')).toBeNull()
  act(() => observer!.emit(false))
  expect(bar().getAttribute('data-pinned')).toBe('')
  expect(bar().querySelector('[data-slot="page-sticky-name"]')).toBeNull()
  act(() => observer!.emit(true))
  expect(bar().getAttribute('data-pinned')).toBeNull()
})

it('keeps the classic shell’s header and body stacked, with no pinned bar', () => {
  $shellChoice.set(false)
  const { container } = render(<Page />)

  expect(container.querySelector('[data-slot="page-scroll"]')).toBeNull()
  expect(container.querySelector('[data-slot="page-sticky-bar"]')).toBeNull()
  expect(container.querySelector('.page-search-body')?.contains(screen.getByRole('status'))).toBe(true)
  expect(screen.getByPlaceholderText('Search capabilities')).toBeTruthy()
  expect(container.querySelector('[data-tour="page-tabs"]')).toBeTruthy()
})

it('moves a page’s own search and filters into the slim bar, and leaves them in the body in classic', () => {
  function Directory() {
    return (
      <PageSearchShell pageTitle="Connections" searchHidden tabs={[{ id: 'all', label: 'All' }]}>
        <PageStickyControls>
          <div data-testid="toolbar">toolbar</div>
        </PageStickyControls>
        <output>body</output>
      </PageSearchShell>
    )
  }

  $shellChoice.set(true)
  const { container, rerender } = render(<Directory />)
  expect(container.querySelector('[data-slot="page-sticky-bar"] [data-testid="toolbar"]')).toBeTruthy()
  expect(container.querySelector('.page-search-body [data-testid="toolbar"]')).toBeNull()

  act(() => $shellChoice.set(false))
  rerender(<Directory />)
  expect(container.querySelector('[data-slot="page-sticky-bar"]')).toBeNull()
  expect(container.querySelector('.page-search-body [data-testid="toolbar"]')).toBeTruthy()
})
