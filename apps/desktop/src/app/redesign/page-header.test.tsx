import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { stubMenuDomApis } from '@/test/jsdom'

import {
  PageHeader,
  PageHeaderSentinel,
  PageStickyBar,
  type PageTab,
  PageTabs,
  usePageStickyTitle
} from './page-header'

// A tapped tab scrolls itself into view; jsdom has no scrollIntoView.
stubMenuDomApis()

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const TABS: PageTab[] = [
  { id: 'skills', label: 'Skills', meta: 39 },
  { id: 'plugins', label: 'Plugins', meta: null },
  { id: 'tools', label: 'Tools' }
]

function Page() {
  const [tab, setTab] = useState('skills')

  return (
    <PageHeader
      actions={<button type="button">Refresh</button>}
      description="Everything Hermes can use."
      tabs={<PageTabs label="Capabilities" onChange={setTab} tabs={TABS} value={tab} />}
      title="Capabilities"
    />
  )
}

it('names the page and exposes its tabs as one tab list with a single selected tab', () => {
  render(<Page />)

  expect(screen.getByRole('heading', { level: 1, name: 'Capabilities' })).toBeTruthy()
  expect(screen.getByText('Everything Hermes can use.')).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Refresh' })).toBeTruthy()
  expect(screen.getByRole('tablist', { name: 'Capabilities' })).toBeTruthy()

  const selected = screen.getAllByRole('tab').filter(tab => tab.getAttribute('aria-selected') === 'true')
  expect(selected.map(tab => tab.textContent)).toEqual(['Skills39'])

  fireEvent.click(screen.getByRole('tab', { name: /Plugins/ }))
  expect(screen.getByRole('tab', { name: /Plugins/ }).getAttribute('aria-selected')).toBe('true')
  expect(screen.getByRole('tab', { name: /Skills/ }).getAttribute('aria-selected')).toBe('false')
})

it('orders the H1, description and actions so a narrow pane stacks them title-first', () => {
  const { container } = render(
    <PageHeader
      actions={<button type="button">Create agent</button>}
      description="Every agent on this device."
      title="Agents"
    />
  )

  const heading = screen.getByRole('heading', { level: 1, name: 'Agents' })
  const description = screen.getByText('Every agent on this device.')
  const actions = container.querySelector<HTMLElement>('.portal-page-header-actions')!

  // The compact layout (container query, portal-page-header.css) paints these rows in source order:
  // a full-width title, then its description, then the actions. Nothing is reordered visually.
  expect(heading.compareDocumentPosition(description) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(description.compareDocumentPosition(actions) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(actions.contains(screen.getByRole('button', { name: 'Create agent' }))).toBe(true)
})

it('keeps only the selected tab in the tab order and moves selection with arrow, Home and End keys', () => {
  render(<Page />)
  const tab = (name: RegExp) => screen.getByRole('tab', { name })

  expect(tab(/Skills/).tabIndex).toBe(0)
  expect(tab(/Plugins/).tabIndex).toBe(-1)

  tab(/Skills/).focus()
  fireEvent.keyDown(tab(/Skills/), { key: 'ArrowRight' })
  expect(tab(/Plugins/).getAttribute('aria-selected')).toBe('true')
  expect(tab(/Plugins/).ownerDocument.activeElement).toBe(tab(/Plugins/))

  fireEvent.keyDown(tab(/Plugins/), { key: 'End' })
  expect(tab(/Tools/).getAttribute('aria-selected')).toBe('true')

  fireEvent.keyDown(tab(/Tools/), { key: 'ArrowRight' })
  expect(tab(/Skills/).getAttribute('aria-selected')).toBe('true')

  fireEvent.keyDown(tab(/Skills/), { key: 'ArrowLeft' })
  expect(tab(/Tools/).getAttribute('aria-selected')).toBe('true')

  fireEvent.keyDown(tab(/Tools/), { key: 'Home' })
  expect(tab(/Skills/).getAttribute('aria-selected')).toBe('true')
})

it('shows a loading placeholder in place of a count that has not arrived', () => {
  render(<Page />)

  expect(screen.getByRole('tab', { name: /Plugins/ }).querySelector('[data-slot="count-skeleton"]')).toBeTruthy()
  expect(screen.getByRole('tab', { name: /Tools/ }).querySelector('[data-slot="count-skeleton"]')).toBeNull()
})

it('names the page by its H1 alone, with an eyebrow above it and a badge beside it', () => {
  render(
    <PageHeader
      badge={<span>Hermes machine</span>}
      eyebrow={<span>~/.hermes</span>}
      tabs={<PageTabs label="Agent" onChange={() => {}} tabs={TABS} value="skills" variant="segmented" />}
      title="research"
    />
  )

  expect(screen.getByRole('heading', { level: 1, name: 'research' })).toBeTruthy()
  expect(screen.getByText('~/.hermes')).toBeTruthy()
  expect(screen.getByText('Hermes machine')).toBeTruthy()
})

it('keeps the tab roles and keys on the segmented tab bar', () => {
  function Segmented() {
    const [tab, setTab] = useState('skills')

    return <PageTabs label="Agent" onChange={setTab} tabs={TABS} value={tab} variant="segmented" />
  }

  render(<Segmented />)
  const tab = (name: RegExp) => screen.getByRole('tab', { name })

  expect(screen.getByRole('tablist', { name: 'Agent' })).toBeTruthy()
  tab(/Skills/).focus()
  fireEvent.keyDown(tab(/Skills/), { key: 'End' })
  expect(tab(/Tools/).getAttribute('aria-selected')).toBe('true')
  expect(tab(/Tools/).ownerDocument.activeElement).toBe(tab(/Tools/))
  expect(tab(/Tools/).tabIndex).toBe(0)
  expect(tab(/Skills/).tabIndex).toBe(-1)
})

it('pins the tabs without repeating the page title in the sticky bar (HADESK-236)', () => {
  const tabs = <PageTabs label="Capabilities" onChange={() => {}} tabs={TABS} value="skills" />
  const { container, rerender } = render(<PageStickyBar tabs={tabs} title="Capabilities" />)
  const bar = () => container.querySelector<HTMLElement>('[data-slot="page-sticky-bar"]')!

  expect(bar().getAttribute('data-pinned')).toBeNull()
  expect(bar().querySelector('[role="tablist"]')).toBeTruthy()
  expect(bar().querySelector('[data-slot="page-sticky-name"]')).toBeNull()

  rerender(<PageStickyBar showTitle tabs={tabs} title="Capabilities" />)
  expect(bar().getAttribute('data-pinned')).toBe('')
  expect(bar().querySelector('[data-slot="page-sticky-name"]')).toBeNull()
})

// The browser's contract: the root's box, shrunk by a negative top rootMargin, is what the sentinel
// has to stay inside. `sentinelTop` is the sentinel's offset from the scroller's top edge, and the
// scroller is `ROOT_HEIGHT` tall.
const ROOT_HEIGHT = 600
const observers: { emit: (sentinelTop: number) => void }[] = []

class Observer {
  private readonly callback: IntersectionObserverCallback
  private readonly marginTop: number

  constructor(callback: IntersectionObserverCallback, options?: IntersectionObserverInit) {
    this.callback = callback
    this.marginTop = parseFloat(options?.rootMargin ?? '0') || 0
    observers.push(this)
  }

  observe() {}
  unobserve() {}
  disconnect() {}
  takeRecords() {
    return []
  }
  emit(sentinelTop: number) {
    const lineTop = -this.marginTop
    const isIntersecting = sentinelTop >= lineTop && sentinelTop <= ROOT_HEIGHT

    const entry = {
      boundingClientRect: { top: sentinelTop, bottom: sentinelTop } as DOMRectReadOnly,
      isIntersecting,
      rootBounds: { top: lineTop, bottom: ROOT_HEIGHT } as DOMRectReadOnly
    } as IntersectionObserverEntry

    this.callback([entry], this as unknown as IntersectionObserver)
  }
}

function StickyPage() {
  const [root, setRoot] = useState<HTMLDivElement | null>(null)
  const [sentinel, setSentinel] = useState<HTMLDivElement | null>(null)
  const pinned = usePageStickyTitle(root, sentinel)

  return (
    <div ref={setRoot} style={{ paddingTop: '24px' }}>
      <PageHeader actions={<button type="button">Refresh</button>} title="Agent" />
      <PageHeaderSentinel ref={setSentinel} />
      <PageStickyBar showTitle={pinned} title="Agent" />
    </div>
  )
}

function renderStickyPage() {
  vi.stubGlobal('IntersectionObserver', Observer)
  const { container } = render(<StickyPage />)

  return {
    bar: () => container.querySelector<HTMLElement>('[data-slot="page-sticky-bar"]')!,
    observer: observers.at(-1)!
  }
}

it('flags the bar as soon as it sticks under the scroller top padding, not a padding later (HADESK-393)', () => {
  const { bar, observer } = renderStickyPage()

  // Below the padding the bar still scrolls with the page: unflagged, see-through over the hero.
  act(() => observer.emit(40))
  expect(bar().getAttribute('data-pinned')).toBeNull()

  // Inside the 24px band the bar is already stuck (sticky stops at the padding): it must be opaque.
  act(() => observer.emit(10))
  expect(bar().getAttribute('data-pinned')).toBe('')
})

it('leaves the bar unpinned at rest in a pane too short to show the sentinel', () => {
  // A short pane at scrollTop 0: the sentinel sits below the scroller's bottom, outside the root but
  // not scrolled past. A pinned bar paints its opaque fill up over the header and eats its clicks.
  const { bar, observer } = renderStickyPage()

  act(() => observer.emit(ROOT_HEIGHT + 100))
  expect(bar().getAttribute('data-pinned')).toBeNull()
  expect(bar().getAttribute('data-title-visible')).toBeNull()

  // Once it does scroll past the stick line, the bar pins as before.
  act(() => observer.emit(-50))
  expect(bar().getAttribute('data-pinned')).toBe('')
})


it('keeps the sticky bar free of a second compact navigation trigger (HADESK-999)', () => {
  const { container } = render(<PageStickyBar title="Capabilities" />)
  const bar = container.querySelector<HTMLElement>('[data-slot="page-sticky-bar"]')!

  expect(bar.querySelector('[data-slot="page-nav-toggle"]')).toBeNull()
  expect(bar.querySelector('[data-slot="compact-nav-toggle"]')).toBeNull()
})
