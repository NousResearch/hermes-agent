/**
 * The Inbox page's own presentation state. The layout is this machine's preference (global: it is
 * about how this app shows a list, not about any profile's results), so it persists; the sidebar is
 * the default, and only a chosen table is stored. Whether the Inbox is open in that layout, and where
 * the reader is in it (selection, search, unread filter, list scroll), live for the window's life
 * only, so opening a result into its chat and coming back lands where the reader left off; the
 * reader position also starts fresh on a profile or connection switch.
 */
import { atom, computed } from 'nanostores'

import { togglePaneReveal } from '@/components/pane-shell'
import { isNarrowViewport } from '@/components/pane-shell/tree/store'
import { persistentAtom } from '@/lib/persisted'
import { routePathname } from '@/lib/route-owner'
import { $activeConnectionId } from '@/store/connections'
import { $inboxAvailable, type InboxItem } from '@/store/inbox'
import { CHAT_SIDEBAR_PANE_ID, setSidebarOpen } from '@/store/layout'
import { $activeGatewayProfile } from '@/store/profile'

export type InboxLayout = 'sidebar' | 'table'

export const $inboxLayout = persistentAtom<InboxLayout>('hermes.desktop.inboxLayout.v1', 'sidebar', {
  decode: raw => (raw === 'table' ? 'table' : 'sidebar'),
  encode: value => (value === 'table' ? value : null)
})

export function setInboxLayout(layout: InboxLayout): void {
  $inboxLayout.set(layout)
}

/** Whether the reader is in the Inbox's sidebar layout right now. Window-lifetime only, apart from
 *  the preference: every launch starts on Chats, and leaving for Chats keeps the preference. */
const $inboxSidebarOpen = atom(false)

/** The chat route the sidebar's reveal waits for (its pathname). Off the chat a narrow sheet is
 *  route-collapsed and the route change closes any open sheet, so a reveal sent before the
 *  navigation lands is refused or dismissed; and the window may cross wide/narrow on the way, so
 *  only the arrival knows whether the dock or the sheet comes back. */
let pendingArrival: null | string = null

/** The sidebar comes back for the window as it is now: the folded dock on a wide window, the
 *  sessions sheet on a narrow one, whose reveal leaves the dock's own choice alone. */
function revealInboxSidebar(): void {
  if (isNarrowViewport()) {
    togglePaneReveal(CHAT_SIDEBAR_PANE_ID, 'open')
  } else {
    setSidebarOpen(true)
  }
}

/** Opening the Inbox with the sidebar layout preferred (the rail, even when the Inbox is already the
 *  open destination, or the table's layout switch) shows its results in the chat sidebar, so the
 *  sidebar itself comes back. `arrival` is the chat route a navigation is about to land on: the
 *  reveal waits for it (settleInboxSidebarArrival). */
export function openInboxSidebar(arrival?: string): void {
  $inboxSidebarOpen.set(true)
  pendingArrival = null

  if (arrival) {
    pendingArrival = routePathname(arrival)
  } else {
    revealInboxSidebar()
  }
}

/** The shell's navigation surface calls this once per route change, after the route's layout and
 *  the sheet dismissal it causes: the waiting reveal runs only on the chat route it waited for, and
 *  any other route (a competing navigation) drops it, so it never replays later. */
export function settleInboxSidebarArrival(pathname: string): void {
  const arrival = pendingArrival
  pendingArrival = null

  if (arrival === pathname) {
    revealInboxSidebar()
  }
}

/** The surface that would settle the arrival unmounted: nothing may open the sheet later. */
export function cancelInboxSidebarArrival(): void {
  pendingArrival = null
}

/** Chats and Back to chats: the chat sidebar shows the chats again, the preference stays. */
export function leaveInboxSidebar(): void {
  $inboxSidebarOpen.set(false)
  pendingArrival = null
}

/** Portal's chat sidebar shows the Inbox results instead of the chats. Only a backend that serves
 *  `inbox.list` can fill it; an older one keeps the chats. */
export const $inboxSidebarShown = computed(
  [$inboxSidebarOpen, $inboxLayout, $inboxAvailable],
  (open, layout, available) => open && layout === 'sidebar' && available
)

/** The result the sidebar layout's reading pane shows (a session id), or null for none yet. */
export const $inboxSelected = atom<null | string>(null)

/** The sidebar list's search text, matched against each result's job name and preview. */
export const $inboxSearch = atom('')
/** The sidebar list shows only unread results. */
export const $inboxUnreadOnly = atom(false)

export function filterInboxItems(items: InboxItem[], query: string, unreadOnly: boolean): InboxItem[] {
  const needle = query.trim().toLocaleLowerCase()

  return items.filter(
    item =>
      (!unreadOnly || item.unread) &&
      (!needle || `${item.job_name}\n${item.preview}`.toLocaleLowerCase().includes(needle))
  )
}

// The list's scroll offset is restored once per mount and never painted, so it stays out of an atom.
let listScrollTop = 0

export function inboxListScrollTop(): number {
  return listScrollTop
}

export function rememberInboxListScroll(top: number): void {
  listScrollTop = top
}

// The reader position belongs to one profile's results on one connection (session ids collide
// across stores), so a real switch starts the next scope fresh, mounted or not. The layout and
// whether the Inbox is open are this window's, and stay.
const readerScopeKey = () => `${$activeConnectionId.get() ?? ''}\u0000${$activeGatewayProfile.get()}`
let readerScope = readerScopeKey()

function onReaderScope(): void {
  const scope = readerScopeKey()

  if (scope === readerScope) {
    return
  }

  readerScope = scope
  $inboxSelected.set(null)
  $inboxSearch.set('')
  $inboxUnreadOnly.set(false)
  listScrollTop = 0
}

$activeConnectionId.listen(onReaderScope)
$activeGatewayProfile.listen(onReaderScope)

/** @internal Tests: back to the default layout and a fresh reader position. */
export function _resetInboxLayoutForTests(): void {
  $inboxLayout.set('sidebar')
  $inboxSidebarOpen.set(false)
  pendingArrival = null
  $inboxSelected.set(null)
  $inboxSearch.set('')
  $inboxUnreadOnly.set(false)
  listScrollTop = 0
}
