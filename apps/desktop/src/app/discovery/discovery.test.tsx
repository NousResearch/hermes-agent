import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { $widthClass } from '@/app/redesign/breakpoints'
import { $cronJobs } from '@/store/cron'
import { bindDesktopMetrics, resetDesktopMetricsForTests } from '@/store/desktop-metrics'
import { clearEditorialNotices, setEditorialNotices } from '@/store/editorial-notices'
import { $firstTimeSplash } from '@/store/first-time-splash'
import { $globalNavCollapsed } from '@/store/global-nav'
import { $guidanceLedger } from '@/store/guidance-ledger'
import { $itemIndex } from '@/store/item-index'
import { $newVersionReady } from '@/store/new-version'
import { $trayCleared, $traySeen } from '@/store/notification-tray'
import { $renameSplash } from '@/store/rename-splash'
import { $sessions, $sessionsLoadError, $sessionsLoading } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { ChatDiscovery } from './chat-discovery'
import { discoveryCopy } from './discovery-copy'
import { firstTimeCopy } from './first-time-copy'
import { NotificationBell } from './notification-tray'
import { SplashCoveredRoutes } from './splash-layer'

const copy = discoveryCopy('en')
const makeItYours = firstTimeCopy('en').splash.style.action
const chat = { id: 'chat-1', title: 'Quarterly plan' } as SessionInfo

/** The redesigned shell's pieces the splash deals with: the rail (with its bell) and the chat area
 *  with what discovery lays over it. */
function renderShell() {
  return render(
    <MemoryRouter>
      <nav data-slot="global-nav">
        <button data-nav-spot="artifacts" type="button">
          Library
        </button>
        <NotificationBell />
      </nav>
      <main>
        <SplashCoveredRoutes
          chat={
            <Route
              element={
                <>
                  <textarea aria-label="Message" />
                  <ChatDiscovery primary routedSessionId="chat-1" />
                </>
              }
              index
            />
          }
          pages={null}
        />
      </main>
    </MemoryRouter>
  )
}

const splash = () => screen.queryByRole('region', { name: copy.renameSplash.title })

/** DOM order is Tab order: the redesign reads the primary on the far right without reversing it. */
function precedes(first: HTMLElement, second: HTMLElement): boolean {
  return (first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0
}

beforeEach(() => {
  window.localStorage.clear()
  resetDesktopMetricsForTests()
  $apiRequestScope.set({ connectionId: 'gateway', profile: 'default' })
  bindDesktopMetrics(null, 'gateway|default')
  $shellChoice.set(true)
  $globalNavCollapsed.set(false)
  $guidanceLedger.set({})
  $traySeen.set([])
  $trayCleared.set([])
  clearEditorialNotices()
  $renameSplash.set(null)
  $firstTimeSplash.set(null)
  $itemIndex.set({})
  $newVersionReady.set(false)
  $cronJobs.set([])
  $sessions.set([])
  $sessionsLoadError.set(false)
  $sessionsLoading.set(true)
})

afterEach(() => {
  cleanup()
  resetDesktopMetricsForTests()
  vi.unstubAllGlobals()
})

describe('the rename splash in the shell', () => {
  it('appears for someone with prior chats once the list settles, over an inert chat', () => {
    renderShell()
    expect(splash()).toBeNull()

    act(() => {
      $sessions.set([chat])
      $sessionsLoading.set(false)
    })

    expect(splash()).not.toBeNull()
    expect(screen.getByLabelText('Message').closest('[inert]')).not.toBeNull()
    expect(screen.getByRole('button', { name: /Sessions, now Chats/ })).toBeTruthy()
  })

  it('never appears on a new install, even once its first chat exists', () => {
    renderShell()
    act(() => $sessionsLoading.set(false))
    act(() => $sessions.set([chat]))

    expect(splash()).toBeNull()
  })

  it('closes on any nav click, lets the click through, and does not come back', () => {
    const onNav = vi.fn()
    renderShell()
    screen.getByRole('button', { name: 'Library' }).addEventListener('click', onNav)
    act(() => {
      $sessions.set([chat])
      $sessionsLoading.set(false)
    })

    fireEvent.click(screen.getByRole('button', { name: 'Library' }))

    expect(splash()).toBeNull()
    expect(onNav).toHaveBeenCalledTimes(1)
    expect($guidanceLedger.get().renameSplash).toBe('seen')
    expect(screen.getByLabelText('Message').closest('[inert]')).toBeNull()
  })

  it('closes from its own button and from Escape', () => {
    renderShell()
    act(() => {
      $sessions.set([chat])
      $sessionsLoading.set(false)
    })

    fireEvent.click(screen.getByRole('button', { name: copy.renameSplash.done }))
    expect(splash()).toBeNull()

    act(() => $renameSplash.set('reopened'))
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(splash()).toBeNull()
  })

  it('gives Make it yours the splash surface, so the card keeps the splash card padding', () => {
    renderShell()
    act(() => {
      $sessions.set([chat])
      $sessionsLoading.set(false)
    })

    fireEvent.click(screen.getByRole('button', { name: makeItYours }))

    const card = window.document.querySelector('.discovery-theme-controls')
    const surface = card?.closest('.discovery-splash')

    // The 16 / 32 card padding is the splash's own inset, inherited from `.discovery-splash`; a
    // style step rendered outside it loses the variable and the card's padding collapses to zero.
    expect(card).not.toBeNull()
    expect(surface).not.toBeNull()
    expect(surface?.getAttribute('data-splash')).toBe('rename')
  })

  it('never shows a Library count while the index is still reading its chats, only once it knows', () => {
    // The list was checked a moment ago (so no new check starts), but the chats' items are still being
    // read: the count so far is not the count.
    const snapshot = { checkedAt: Date.now(), chats: {}, removed: {} }
    $itemIndex.set({ local: { snapshot, refreshing: true, error: null, failures: [] } })
    renderShell()
    act(() => {
      $sessions.set([chat])
      $sessionsLoading.set(false)
    })

    const renamed = copy.renameSplash.renamed(copy.classicNames.artifacts, 'Library')
    const line = copy.renameSplash.lines.library

    expect(screen.getByRole('button', { name: /Artifacts, now Library/ }).getAttribute('aria-label')).toBe(
      `${renamed}: ${line}`
    )

    act(() => $itemIndex.set({ local: { snapshot, refreshing: false, error: null, failures: [] } }))
    expect(screen.getByRole('button', { name: /Artifacts, now Library/ }).getAttribute('aria-label')).toBe(
      `${renamed} (0): ${line}`
    )
  })

  it('shows the kept Library count without reading chat transcripts to refresh it', () => {
    renderShell()
    act(() => {
      $sessions.set([chat])
      $sessionsLoading.set(false)
    })

    expect(splash()).not.toBeNull()
    expect(Object.values($itemIndex.get()).some(owner => owner.refreshing)).toBe(false)
  })

  it('says every row’s line at rest, and lights a row’s place only once it is hovered or focused', () => {
    renderShell()
    act(() => {
      $sessions.set([chat])
      $sessionsLoading.set(false)
    })

    expect(screen.getByText(copy.renameSplash.lines.library)).toBeTruthy()
    expect(window.document.querySelector('[data-slot="nav-spotlight"]')).toBeNull()

    const library = screen.getByRole('button', { name: /Artifacts, now Library/ })
    fireEvent.focus(library)
    expect(library.closest('li')?.hasAttribute('data-active')).toBe(true)
    expect(window.document.querySelector('[data-slot="nav-spotlight"]')).not.toBeNull()
  })
})

describe('the notifications tray', () => {
  it('lights the bell once the splash is seen, reopens the splash from its entry, and reads it only on action', () => {
    renderShell()
    const bell = screen.getByRole('button', { name: copy.tray.title })
    expect(bell.getAttribute('aria-description')).toBeNull()

    act(() => $guidanceLedger.set({ renameSplash: 'seen' }))
    expect(bell.getAttribute('aria-description')).toBe(copy.tray.unseen)

    fireEvent.click(bell)
    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    expect(within(tray).getByRole('heading', { name: copy.tray.fromHermes })).toBeTruthy()
    const entry = within(tray).getByRole('article')
    expect(within(entry).getByText(copy.renameItem.title)).toBeTruthy()
    expect(entry.hasAttribute('data-unread')).toBe(true)
    expect(within(entry).getByText(copy.tray.unread)).toBeTruthy()
    // Opening is not reading: the bell keeps its news until the row's action runs.
    expect(bell.getAttribute('aria-description')).toBe(copy.tray.unseen)

    fireEvent.click(within(entry).getByRole('button', { name: copy.renameItem.action }))
    expect($renameSplash.get()).toBe('reopened')
    expect(splash()).not.toBeNull()
  })

  it('keeps a row read across a reopen once its action ran', () => {
    renderShell()
    act(() => $guidanceLedger.set({ renameSplash: 'seen' }))
    const bell = screen.getByRole('button', { name: copy.tray.title })

    fireEvent.click(bell)
    const entry = within(screen.getByRole('dialog', { name: copy.tray.title })).getByRole('article')
    fireEvent.click(within(entry).getByRole('button', { name: copy.renameItem.action }))
    expect(bell.getAttribute('aria-description')).toBeNull()

    fireEvent.click(bell)
    const reopened = within(screen.getByRole('dialog', { name: copy.tray.title })).getByRole('article')
    expect(reopened.hasAttribute('data-unread')).toBe(false)
    expect(within(reopened).queryByText(copy.tray.unread)).toBeNull()
    // The action keeps its destination and its label, as a tertiary underlined link.
    expect(within(reopened).getByRole('button', { name: copy.renameItem.action })).toBeTruthy()
  })

  it('carries the open state on the bell while its tray is open, and drops it on close', () => {
    renderShell()
    const bell = screen.getByRole('button', { name: copy.tray.title })
    expect(bell.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(bell)
    expect(screen.getByRole('dialog', { name: copy.tray.title })).toBeTruthy()
    expect(bell.getAttribute('aria-expanded')).toBe('true')

    fireEvent.keyDown(document, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: copy.tray.title })).toBeNull()
    expect(bell.getAttribute('aria-expanded')).toBe('false')
  })

  it('carries the open state on the collapsed bell icon too', () => {
    $globalNavCollapsed.set(true)
    renderShell()
    const bell = screen.getByRole('button', { name: copy.tray.title })
    expect(bell.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(bell)
    expect(bell.getAttribute('aria-expanded')).toBe('true')

    fireEvent.keyDown(document, { key: 'Escape' })
    expect(bell.getAttribute('aria-expanded')).toBe('false')
  })

  it('announces a newer deployed build with a way to load it now', () => {
    renderShell()
    act(() => $newVersionReady.set(true))
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const entry = within(screen.getByRole('dialog', { name: copy.tray.title })).getByRole('article')
    expect(within(entry).getByText(copy.newVersion.title)).toBeTruthy()
    expect(within(entry).getByRole('button', { name: copy.newVersion.refresh })).toBeTruthy()
  })

  it('reopens the introduction from its own button, and Mark all read demotes every row and disables itself', () => {
    renderShell()
    act(() => {
      $guidanceLedger.set({ renameSplash: 'seen' })
      $newVersionReady.set(true)
    })
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    expect(within(tray).getByText(copy.tray.notifications(2))).toBeTruthy()
    expect(
      within(tray)
        .getAllByRole('article')
        .every(card => card.hasAttribute('data-unread'))
    ).toBe(true)
    const markAll = within(tray).getByRole('button', { name: copy.tray.markAllRead })
    expect(markAll.hasAttribute('disabled')).toBe(false)

    fireEvent.click(markAll)
    expect(
      within(tray)
        .getAllByRole('article')
        .every(card => !card.hasAttribute('data-unread'))
    ).toBe(true)
    expect(within(tray).queryByText(copy.tray.unread)).toBeNull()
    expect(within(tray).getByRole('button', { name: copy.tray.markAllRead }).hasAttribute('disabled')).toBe(true)

    fireEvent.click(within(tray).getByRole('button', { name: copy.tray.openIntroduction }))
    expect($renameSplash.get()).toBe('reopened')
    expect(splash()).not.toBeNull()
  })

  it("dismisses a notification from its row: it leaves the tray, while the introduction's button stays", () => {
    renderShell()
    act(() => {
      $guidanceLedger.set({ renameSplash: 'seen' })
      $newVersionReady.set(true)
    })
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    expect(within(tray).getAllByRole('article')).toHaveLength(2)

    const intro = within(tray).getByText(copy.renameItem.title).closest('article')!
    fireEvent.click(within(intro).getByRole('button', { name: copy.tray.dismissNamed(copy.renameItem.title) }))
    expect(within(tray).queryByText(copy.renameItem.title)).toBeNull()
    // The row is gone, but its button stands for it: the introduction stays one click away.
    expect(within(tray).getByRole('button', { name: copy.tray.openIntroduction })).toBeTruthy()
    expect(within(tray).getAllByRole('article')).toHaveLength(1)
    expect(tray.querySelector('.discovery-tray-total')?.textContent).toBe(copy.tray.notifications(1))

    fireEvent.click(within(tray).getByRole('button', { name: copy.tray.dismissNamed(copy.newVersion.title) }))
    expect(within(tray).getByText(copy.tray.empty)).toBeTruthy()
  })

  it('still reopens the introduction from its button once its row is cleared and nothing is listed', () => {
    renderShell()
    act(() => $guidanceLedger.set({ renameSplash: 'seen' }))
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const intro = within(tray).getByText(copy.renameItem.title).closest('article')!
    fireEvent.click(within(intro).getByRole('button', { name: copy.tray.dismissNamed(copy.renameItem.title) }))

    // The splash's row is cleared to an empty tray: the way back must not go with it.
    expect(within(tray).queryByText(copy.renameItem.title)).toBeNull()
    expect(within(tray).getByText(copy.tray.empty)).toBeTruthy()
    fireEvent.click(within(tray).getByRole('button', { name: copy.tray.openIntroduction }))
    expect($renameSplash.get()).toBe('reopened')
    expect(splash()).not.toBeNull()
  })

  it('says a newer build in the chat without reloading; Later puts it away and the tray keeps it', () => {
    renderShell()
    act(() => $newVersionReady.set(true))

    const notice = screen.getByRole('region', { name: copy.newVersion.title })
    expect(within(notice).getByText(copy.newVersion.notice)).toBeTruthy()
    expect(
      precedes(
        within(notice).getByRole('button', { name: copy.newVersion.later }),
        within(notice).getByRole('button', { name: copy.newVersion.refresh })
      )
    ).toBe(true)
    fireEvent.click(within(notice).getByRole('button', { name: copy.newVersion.later }))
    expect(screen.queryByRole('region', { name: copy.newVersion.title })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))
    const entry = within(screen.getByRole('dialog', { name: copy.tray.title })).getByRole('article')
    expect(within(entry).getByText(copy.newVersion.title)).toBeTruthy()
  })

  it('lists nothing for a new install and says so', () => {
    renderShell()
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    expect(screen.getByText(copy.tray.empty)).toBeTruthy()
  })

  it('renders CMS editorial cards with mapped pixel icons, metadata and a safe external action', () => {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })
    setEditorialNotices([
      {
        category: 'article',
        cta: { destination: 'https://hermesagent.com/blog/guide', external: true, label: 'Read the guide' },
        headline: 'A field guide to agents',
        id: 'guide',
        publishedAt: new Date(Date.now() - 60 * 60 * 1000).toISOString(),
        sourceLabel: 'Hermes blog',
        summary: 'How to put an agent to work.',
        section: 'from-hermes'
      },
      { category: 'mystery', headline: 'Something else', id: 'mystery' }
    ])
    renderShell()
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const guide = within(tray).getByText('A field guide to agents').closest('article')!
    expect(guide.getAttribute('data-category')).toBe('article')
    expect(guide.querySelector('[data-pixel-icon="book-open"]')).not.toBeNull()
    expect(within(guide).getByText('Hermes blog')).toBeTruthy()
    expect(guide.querySelector('time')?.textContent).toBeTruthy()
    expect(guide.querySelector('[data-pixel-icon="external-link"]')).not.toBeNull()

    fireEvent.click(within(guide).getByRole('button', { name: /Read the guide/ }))
    expect(openExternal).toHaveBeenCalledWith('https://hermesagent.com/blog/guide')
    // The action reads the card where it stands: no need to reopen to see it demoted.
    expect(guide.hasAttribute('data-unread')).toBe(false)
    expect(guide.querySelector('button.discovery-tray-card-cta')?.getAttribute('data-emphasis')).toBe('tertiary')

    // An unknown editorial type is a neutral message badge, never an info dot.
    const unknown = within(tray).getByText('Something else').closest('article')!
    expect(unknown.querySelector('[data-pixel-icon="message"]')).not.toBeNull()

    // The action read the card: a reopen shows it read, with its label kept.
    fireEvent.click(within(tray).getByRole('button', { name: copy.tray.closeTray }))
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))
    const reopened = within(screen.getByRole('dialog', { name: copy.tray.title }))
      .getByText('A field guide to agents')
      .closest('article')!
    expect(reopened.hasAttribute('data-unread')).toBe(false)
    expect(within(reopened).getByRole('button', { name: /Read the guide/ }).textContent).toContain(
      copy.tray.opensInNewTab
    )
  })

  it('files an editorial card under the section it was authored for', () => {
    setEditorialNotices([
      { category: 'update', headline: 'A new engine', id: 'engine', section: 'app-updates' },
      { category: 'article', headline: 'A field guide', id: 'guide', section: 'from-hermes' }
    ])
    renderShell()
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const updates = tray.querySelector<HTMLElement>('section[data-section="app-updates"]')!
    const hermes = tray.querySelector<HTMLElement>('section[data-section="from-hermes"]')!
    expect(within(updates).getByText('A new engine')).toBeTruthy()
    expect(within(updates).queryByText('A field guide')).toBeNull()
    expect(within(hermes).getByText('A field guide')).toBeTruthy()
    expect(within(hermes).queryByText('A new engine')).toBeNull()
  })

  it('ramps the scroll veil from 0 to 1 across the first 24px only', () => {
    renderShell()
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const scroller = tray.querySelector<HTMLElement>('[data-slot="tray-scroll"]')!
    const veil = tray.querySelector<HTMLElement>('[data-slot="tray-scroll-veil"]')!

    expect(veil.style.opacity).toBe('0')

    Object.defineProperty(scroller, 'scrollTop', { configurable: true, value: 12 })
    fireEvent.scroll(scroller)
    expect(veil.style.opacity).toBe('0.5')

    Object.defineProperty(scroller, 'scrollTop', { configurable: true, value: 48 })
    fireEvent.scroll(scroller)
    expect(veil.style.opacity).toBe('1')
  })

  it('dismisses one card without reading its neighbour, and announces the new total', () => {
    renderShell()
    act(() => {
      $guidanceLedger.set({ renameSplash: 'seen' })
      $newVersionReady.set(true)
    })
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const intro = within(tray).getByText(copy.renameItem.title).closest('article')!
    fireEvent.click(within(intro).getByRole('button', { name: copy.tray.dismissNamed(copy.renameItem.title) }))

    const update = within(tray).getByText(copy.newVersion.title).closest('article')!
    expect(update.hasAttribute('data-unread')).toBe(true)
    expect(tray.querySelector('[data-slot="tray-announcer"]')?.textContent).toBe(copy.tray.notifications(1))
    expect(window.document.activeElement).toBe(tray.querySelector('[data-slot="tray-scroll"]'))
  })

  it('closes the tray from its header button, which carries the Close tray name', () => {
    renderShell()
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    fireEvent.click(within(tray).getByRole('button', { name: copy.tray.closeTray }))
    expect(screen.queryByRole('dialog', { name: copy.tray.title })).toBeNull()
  })

  it('gives the close control its tooltip, with Escape closing the tip first', () => {
    renderShell()
    act(() => $guidanceLedger.set({ renameSplash: 'seen' }))
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const close = within(tray).getByRole('button', { name: copy.tray.closeTray })
    vi.useFakeTimers()
    fireEvent.pointerMove(close, { pointerType: 'mouse' })
    act(() => {
      vi.advanceTimersByTime(500)
    })
    expect(screen.getByRole('tooltip').textContent).toContain(copy.tray.closeTray)
    vi.useRealTimers()

    fireEvent.keyDown(close, { key: 'Escape' })
    expect(screen.queryByRole('tooltip')).toBeNull()
    expect(screen.getByRole('dialog', { name: copy.tray.title })).toBeTruthy()

    fireEvent.keyDown(close, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: copy.tray.title })).toBeNull()
  })

  it('clears the bell dot and the unread count the moment an unread row is dismissed', () => {
    renderShell()
    act(() => $guidanceLedger.set({ renameSplash: 'seen' }))
    const bell = screen.getByRole('button', { name: copy.tray.title })
    expect(bell.getAttribute('aria-description')).toBe(copy.tray.unseen)
    expect(window.document.querySelector('[data-slot="nav-unread-count"]')).not.toBeNull()

    fireEvent.click(bell)
    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const intro = within(tray).getByText(copy.renameItem.title).closest('article')!
    fireEvent.click(within(intro).getByRole('button', { name: copy.tray.dismissNamed(copy.renameItem.title) }))

    // Dismissing answers the news: the bell drops its dot and its count without waiting for the
    // row's action to run.
    expect(bell.getAttribute('aria-description')).toBeNull()
    expect(window.document.querySelector('[data-slot="nav-unread-count"]')).toBeNull()
    expect(within(tray).queryByText(copy.renameItem.title)).toBeNull()
  })

  it('sends the first Escape to a card’s open tooltip and the second to the tray', () => {
    renderShell()
    act(() => $guidanceLedger.set({ renameSplash: 'seen' }))
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))
    const card = screen.getByText(copy.renameItem.title).closest('article')!
    const dismiss = within(card).getByRole('button', { name: copy.tray.dismissNamed(copy.renameItem.title) })

    vi.useFakeTimers()
    fireEvent.pointerMove(dismiss, { pointerType: 'mouse' })
    act(() => {
      vi.advanceTimersByTime(500)
    })
    expect(screen.getByRole('tooltip').textContent).toContain(copy.tray.dismissNotification)
    vi.useRealTimers()

    fireEvent.keyDown(dismiss, { key: 'Escape' })
    expect(screen.queryByRole('tooltip')).toBeNull()
    expect(screen.getByRole('dialog', { name: copy.tray.title })).toBeTruthy()

    fireEvent.keyDown(dismiss, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: copy.tray.title })).toBeNull()
  })

  it('names the dismissal in its tooltip', () => {
    renderShell()
    act(() => $guidanceLedger.set({ renameSplash: 'seen' }))
    fireEvent.click(screen.getByRole('button', { name: copy.tray.title }))

    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const dismiss = within(tray).getByRole('button', { name: copy.tray.dismissNamed(copy.renameItem.title) })
    vi.useFakeTimers()
    fireEvent.pointerMove(dismiss, { pointerType: 'mouse' })
    act(() => {
      vi.advanceTimersByTime(500)
    })
    expect(screen.getByRole('tooltip').textContent).toContain(copy.tray.dismissNotification)
    vi.useRealTimers()
  })
})

describe('the rail bell in the compact width class', () => {
  it('keeps its icon-only tooltip now the rail is collapsed for it too', async () => {
    $widthClass.set('compact')
    renderShell()
    const bell = screen.getByRole('button', { name: copy.tray.title })

    fireEvent.pointerMove(bell, { pointerType: 'mouse' })
    expect((await screen.findByRole('tooltip')).textContent).toContain(copy.tray.title)

    $widthClass.set('wide')
  })
})
