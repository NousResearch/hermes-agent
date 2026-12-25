import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import type { KeyboardEvent as ReactKeyboardEvent } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { setInterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'
import { $sessions } from '@/store/session'
import { makeCwdSession } from '@/test/session-info'

import { moveRowFocus } from './row-focus'
import { sessionRowKey } from './simplified-session-identity'
import { SimplifiedSessionList } from './simplified-session-list'
import { RevealRowContext } from './windowed-rows'

// Long chat lists in the Portal sidebar (an open project, a search) mount only the rows near the
// sidebar's viewport (HADESK-347).

const noop = () => {}

function mount(sessions: SessionInfo[], options?: Parameters<typeof render>[1]) {
  return render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={new Set()}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>,
    options
  )
}

beforeEach(() => {
  setInterfaceMode('simple')
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $sessions.set([])
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  $sessions.set([])
  $apiRequestScope.set({ connectionId: null, profile: null })
})

const rowKeys = (container: HTMLElement) =>
  [...container.querySelectorAll<HTMLElement>('[data-session-key]')].map(row => row.dataset.sessionKey)

const longList = () => Array.from({ length: 500 }, (_, i) => makeCwdSession('/w/big', { last_active: 10_000 - i }))

/** jsdom has no layout: give every measured row a real chat row's height and the sidebar's own
 *  scroller (which the list windows against) a 400px viewport with a settable scroll position. */
function layOut(listTop: () => number = () => 0) {
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    return this.dataset.slot === 'windowed-rows' ? new DOMRect(0, listTop(), 240, 40) : new DOMRect(0, 0, 240, 40)
  })
  const scroller = window.document.body.appendChild(window.document.createElement('div'))
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
    return this === scroller ? 400 : 40
  })
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(240)
  let scrollTop = 0
  scroller.style.overflowY = 'auto'
  Object.defineProperty(scroller, 'scrollTop', {
    configurable: true,
    get: () => scrollTop,
    set: (value: number) => {
      scrollTop = value
    }
  })
  Object.defineProperty(scroller, 'scrollHeight', { configurable: true, get: () => 500 * 40 })
  const host = scroller.appendChild(window.document.createElement('div'))

  return { host, scroller }
}

it('mounts only the rows near the viewport of a long list, starting from its first chat', () => {
  const { host } = layOut()
  const sessions = longList()
  const { container } = mount(sessions, { container: host })
  const keys = rowKeys(container)

  expect(keys.length).toBeGreaterThan(0)
  expect(keys.length).toBeLessThan(100)
  expect(keys[0]).toBe(sessionRowKey(sessions[0]))
})

it('still mounts every row of a short list', () => {
  const sessions = Array.from({ length: 40 }, () => makeCwdSession('/w/small'))
  const { container } = mount(sessions)

  expect(rowKeys(container)).toHaveLength(40)
})

it('End from the top of a long list focuses its last chat, not the last one mounted', async () => {
  const { host, scroller } = layOut(() => -scroller.scrollTop)
  scroller.addEventListener('keydown', event => moveRowFocus(event as unknown as ReactKeyboardEvent<HTMLElement>))
  const sessions = longList()
  const { container } = mount(sessions, { container: host })
  const first = container.querySelector<HTMLElement>('[data-slot="row-button"]')!

  first.focus()
  fireEvent.keyDown(first, { key: 'End' })
  // The browser fires scroll after scrollTop moves; jsdom does not.
  act(() => {
    fireEvent.scroll(scroller)
  })

  await waitFor(() =>
    expect(window.document.activeElement?.closest<HTMLElement>('[data-session-key]')?.dataset.sessionKey).toBe(
      sessionRowKey(sessions[499])
    )
  )
})

it('re-reads where the list starts when a section moves above it', async () => {
  let spacerAbove = false
  const { host, scroller } = layOut(() => (spacerAbove ? 4000 : 0) - scroller.scrollTop)
  const spacer = scroller.appendChild(window.document.createElement('div'))
  const sessions = longList()
  const { container } = mount(sessions, { container: host })

  // Scrolled 100 rows into the list...
  scroller.scrollTop = 4000
  act(() => {
    fireEvent.scroll(scroller)
  })
  await waitFor(() => expect(rowKeys(container)).not.toContain(sessionRowKey(sessions[0])))

  // ...then a 4,000px section moves in above it: the list's top is back at the viewport's top.
  spacerAbove = true
  await act(async () => {
    scroller.insertBefore(spacer, host)
  })

  await waitFor(() => expect(rowKeys(container)[0]).toBe(sessionRowKey(sessions[0])))
})

it('a pending End gives way when focus moves on before the list reaches its end', async () => {
  const { host, scroller } = layOut(() => -scroller.scrollTop)
  scroller.addEventListener('keydown', event => moveRowFocus(event as unknown as ReactKeyboardEvent<HTMLElement>))
  const sessions = longList()
  const { container } = mount(sessions, { container: host })
  const first = container.querySelector<HTMLElement>('[data-slot="row-button"]')!
  const elsewhere = window.document.body.appendChild(window.document.createElement('button'))

  first.focus()
  fireEvent.keyDown(first, { key: 'End' })
  elsewhere.focus()
  act(() => {
    fireEvent.scroll(scroller)
  })

  // The window reaches the list's end, and focus stays where the user put it.
  await waitFor(() => expect(rowKeys(container)).toContain(sessionRowKey(sessions[499])))
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 100))
  })
  expect(window.document.activeElement).toBe(elsewhere)
})

it('a pending End gives way to a later Home that moves nothing', async () => {
  const { host, scroller } = layOut(() => -scroller.scrollTop)
  scroller.addEventListener('keydown', event => moveRowFocus(event as unknown as ReactKeyboardEvent<HTMLElement>))
  const sessions = longList()
  const { container } = mount(sessions, { container: host })
  const first = container.querySelector<HTMLElement>('[data-slot="row-button"]')!

  first.focus()
  fireEvent.keyDown(first, { key: 'End' })
  // Home on the first row: focus is already there, so no focus event says the user moved on.
  // fireEvent returns false when the handler took the key from the browser.
  expect(fireEvent.keyDown(first, { key: 'Home' })).toBe(false)
  act(() => {
    fireEvent.scroll(scroller)
  })

  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 100))
  })
  // Home undid End's scroll: the first chat stayed mounted and kept focus.
  expect(scroller.scrollTop).toBe(0)
  expect(window.document.activeElement).toBe(first)
})

it('re-reads where the list starts when a section above it changes height', async () => {
  const observers = new Set<{ callback: (entries: ResizeObserverEntry[]) => void; targets: Set<Element> }>()
  vi.stubGlobal(
    'ResizeObserver',
    class {
      private readonly entry: { callback: (entries: ResizeObserverEntry[]) => void; targets: Set<Element> }
      constructor(callback: (entries: ResizeObserverEntry[]) => void) {
        this.entry = { callback, targets: new Set() }
        observers.add(this.entry)
      }
      disconnect() {
        this.entry.targets.clear()
      }
      observe(target: Element) {
        this.entry.targets.add(target)
      }
      unobserve(target: Element) {
        this.entry.targets.delete(target)
      }
    }
  )
  let sectionAbove = 0
  const { host, scroller } = layOut(() => sectionAbove - scroller.scrollTop)
  const section = scroller.insertBefore(window.document.createElement('div'), host)
  const sessions = longList()
  const { container } = mount(sessions, { container: host })

  scroller.scrollTop = 4000
  act(() => {
    fireEvent.scroll(scroller)
  })
  await waitFor(() => expect(rowKeys(container)).not.toContain(sessionRowKey(sessions[0])))

  // The section above grows by 4,000px in place: no DOM changes, only a resize of that section.
  sectionAbove = 4000
  const watching = [...observers].filter(observer => observer.targets.has(section))
  expect(watching.length).toBeGreaterThan(0)
  act(() => watching.forEach(observer => observer.callback([])))

  await waitFor(() => expect(rowKeys(container)[0]).toBe(sessionRowKey(sessions[0])))
})

it('scrolls a chat the sidebar asks to reveal into the window of a long list', async () => {
  const { host, scroller } = layOut(() => -scroller.scrollTop)
  scroller.scrollTo = ((options: ScrollToOptions) => {
    scroller.scrollTop = options.top ?? 0
    scroller.dispatchEvent(new Event('scroll'))
  }) as typeof scroller.scrollTo
  const sessions = longList()
  const target = sessionRowKey(sessions[400])
  let request = { key: target }

  const { container, rerender } = mount(sessions, {
    container: host,
    wrapper: ({ children }) => <RevealRowContext.Provider value={request}>{children}</RevealRowContext.Provider>
  })

  await waitFor(() => expect(rowKeys(container)).toContain(target))

  // Scrolled back to the top, the same chat asked for again is a new request.
  scroller.scrollTo({ top: 0 })
  await waitFor(() => expect(rowKeys(container)).not.toContain(target))
  request = { key: target }
  rerender(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={new Set()}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
  await waitFor(() => expect(rowKeys(container)).toContain(target))
})

it('preserves scrollTop and mounts rows near the viewport when crossing WINDOW_ROWS_AT while scrolled down', async () => {
  const { host, scroller } = layOut(() => 200 - scroller.scrollTop)
  const scrollTo = vi.fn((options: ScrollToOptions) => {
    scroller.scrollTop = options.top ?? 0
    scroller.dispatchEvent(new Event('scroll'))
  })
  scroller.scrollTo = scrollTo as unknown as typeof scroller.scrollTo

  const allSessions = Array.from({ length: 76 }, (_, i) => makeCwdSession('/w/paged', { last_active: 10_000 - i }))
  const pageTwoSessions = allSessions.slice(0, 51)
  const { container, rerender } = mount(pageTwoSessions, { container: host })

  expect(container.querySelector('[data-slot="windowed-rows"]')).toBeNull()
  expect(rowKeys(container)).toHaveLength(51)

  scroller.scrollTop = 1840
  rerender(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={new Set()}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={allSessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )

  await waitFor(() => expect(container.querySelector('[data-slot="windowed-rows"]')).not.toBeNull())
  expect(scroller.scrollTop).toBe(1840)
  expect(scrollTo).not.toHaveBeenCalled()
  await waitFor(() => {
    const keys = rowKeys(container)
    expect(keys).toContain(sessionRowKey(allSessions[50]))
    expect(keys).toContain(sessionRowKey(allSessions[51]))
    expect(keys).not.toContain(sessionRowKey(allSessions[0]))
  })
})

it('preserves scrollTop when a long list mounts below earlier sidebar sections', async () => {
  const { host, scroller } = layOut(() => 1200 - scroller.scrollTop)
  const scrollTo = vi.fn((options: ScrollToOptions) => {
    scroller.scrollTop = options.top ?? 0
    scroller.dispatchEvent(new Event('scroll'))
  })
  scroller.scrollTo = scrollTo as unknown as typeof scroller.scrollTo
  scroller.scrollTop = 1100

  const sessions = Array.from({ length: 100 }, (_, i) => makeCwdSession('/w/lower', { last_active: 10_000 - i }))
  const { container } = mount(sessions, { container: host })

  await waitFor(() => expect(container.querySelector('[data-slot="windowed-rows"]')).not.toBeNull())
  expect(scroller.scrollTop).toBe(1100)
  expect(scrollTo).not.toHaveBeenCalled()
  await waitFor(() => expect(rowKeys(container)[0]).toBe(sessionRowKey(sessions[0])))
})

it('accounts for scrollMargin on the first scrollTo when revealing a chat in a lower windowed list', async () => {
  const { host, scroller } = layOut(() => 1200 - scroller.scrollTop)
  const scrollTo = vi.fn((options: ScrollToOptions) => {
    scroller.scrollTop = options.top ?? 0
    scroller.dispatchEvent(new Event('scroll'))
  })
  scroller.scrollTo = scrollTo as unknown as typeof scroller.scrollTo
  const sessions = longList()
  const target = sessionRowKey(sessions[200])

  const { container } = mount(sessions, {
    container: host,
    wrapper: ({ children }) => <RevealRowContext.Provider value={{ key: target }}>{children}</RevealRowContext.Provider>
  })

  await waitFor(() => expect(rowKeys(container)).toContain(target))
  expect(scroller.scrollTop).toBe(9020)
  expect(scrollTo).toHaveBeenCalledWith(expect.objectContaining({ top: 9020 }))
  expect(scrollTo).not.toHaveBeenCalledWith(expect.objectContaining({ top: 7820 }))
})

it('re-reads where the list starts when a card moves above it inside its own section', async () => {
  let cardAbove = false
  const { host, scroller } = layOut(() => (cardAbove ? 4000 : 0) - scroller.scrollTop)
  // The list and another project's card share a section, whose size a reorder leaves alone.
  const section = scroller.appendChild(window.document.createElement('div'))
  section.append(host)
  const card = section.appendChild(window.document.createElement('div'))
  const sessions = longList()
  const { container } = mount(sessions, { container: host })

  scroller.scrollTop = 4000
  act(() => {
    fireEvent.scroll(scroller)
  })
  await waitFor(() => expect(rowKeys(container)).not.toContain(sessionRowKey(sessions[0])))

  cardAbove = true
  await act(async () => {
    section.insertBefore(card, host)
  })

  await waitFor(() => expect(rowKeys(container)[0]).toBe(sessionRowKey(sessions[0])))
})

it('neither measures nor re-watches the sidebar when a glyph changes deeper in it', async () => {
  const disconnect = vi.fn()
  vi.stubGlobal(
    'ResizeObserver',
    class {
      disconnect = disconnect
      observe() {}
      unobserve() {}
    }
  )
  const { host, scroller } = layOut()
  const section = scroller.insertBefore(window.document.createElement('div'), host)
  const heading = section.appendChild(window.document.createElement('div'))
  const { container } = mount(longList(), { container: host })
  const row = container.querySelector<HTMLElement>('[data-slot="windowed-rows"] [data-index]')!

  await act(async () => {})
  disconnect.mockClear()
  const measure = vi.mocked(HTMLElement.prototype.getBoundingClientRect)
  measure.mockClear()

  await act(async () => {
    heading.append(window.document.createElement('svg'))
    row.append(window.document.createElement('svg'))
  })

  expect(disconnect).not.toHaveBeenCalled()
  expect(measure).not.toHaveBeenCalled()
})
