/**
 * ⌘⇧T for Browser pages. A page comes back exactly as it was: to the chat,
 * agent and machine it belonged to, with its sign-ins, group chat and pin. When
 * that chat is not in front, the app goes there first; the page never moves to
 * another chat, whose agent could then read it.
 */

import { findGroup, findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $layoutTree, moveTreePane } from '@/components/pane-shell/tree/store'

import { shownPageUrl } from './browser-pages'
import { changeClosedPages, pushClosedTab } from './closed-tabs'
import { selectRightRailTab } from './layout'
import {
  $previewReveal,
  $visiblePreviewTabs,
  getPreviewScope,
  type PreviewTab,
  previewTabInAnyProfile,
  rememberActiveTab,
  restorePreviewTab
} from './preview'
import { noteExplicitPreviewOpen, PREVIEW_TILE_PREFIX } from './preview-explicit'
import { $pendingRuntimeByTab, chatMachine, currentSessionId, setPendingRuntime } from './preview-ownership'
import { $activeSessionId } from './session'
import { $focusedStoredSessionId } from './session-focus'

export interface ClosedPage {
  /** Its place in the agent's list. */
  index: number
  machine?: string
  /** The agent whose list, and so whose sign-ins, it was in. */
  profile: string
  /** Opened by a chat that had no saved id yet. */
  runtimeId?: string
  /** The chat in front when it was closed: where to go for a pinned page that no chat opened. */
  shownIn?: string
  slot?: { before: null | string; groupId: string }
  tab: PreviewTab
}

export interface ClosedPageChat {
  chat: string
  /** The agent's pages are the ones on screen already. */
  inView: boolean
  machine?: string
  profile: string
}

const machineOf = (tab: PreviewTab) => chatMachine(tab.sessionId ?? null) || tab.connectionId?.trim() || undefined

/** The Browser pages among `closing` join the closed-tab history. Call before they close. */
export function rememberClosedPages(
  profile: string,
  tabs: readonly PreviewTab[],
  closing: ReadonlySet<string>
): void {
  const tree = $layoutTree.get()

  tabs.forEach((tab, index) => {
    const url = shownPageUrl(tab)

    if (!closing.has(tab.id) || tab.target.kind !== 'url' || !/^(?:file|https?):/i.test(url)) {
      return
    }

    const paneId = `${PREVIEW_TILE_PREFIX}:${tab.id}`
    const group = tree ? findGroupOfPane(tree, paneId) : null

    pushClosedTab({
      index,
      kind: 'page',
      machine: machineOf(tab),
      profile,
      runtimeId: $pendingRuntimeByTab.get().get(tab.id),
      shownIn: currentSessionId($focusedStoredSessionId.get()) ?? undefined,
      ...(group && { slot: { before: group.panes[group.panes.indexOf(paneId) + 1] ?? null, groupId: group.id } }),
      tab: { ...tab, target: { ...tab.target, source: url, url } }
    })
  })
}

/** A chat got its saved id: the pages closed in it before then are its own, as the open ones are. */
export function adoptClosedPages(sessionId: string, isItsOwn: (page: ClosedPage) => boolean): void {
  changeClosedPages(page =>
    isItsOwn(page) ? { ...page, runtimeId: undefined, tab: { ...page.tab, sessionId } } : page
  )
}

/** Whether the page's own chat (for a pin: a chat of its agent on its machine) is in front. */
function isAtHome({ machine, profile, runtimeId, tab }: ClosedPage): boolean {
  const focused = currentSessionId($focusedStoredSessionId.get())
  const here = chatMachine(focused)

  if (getPreviewScope() !== profile || (machine && here && machine !== here)) {
    return false
  }

  return (
    Boolean(tab.pinned) ||
    (currentSessionId(tab.sessionId) === focused && (!runtimeId || runtimeId === $activeSessionId.get()))
  )
}

function show({ slot, tab }: ClosedPage): void {
  const tree = $layoutTree.get()

  if (slot && tree && findGroup(tree, slot.groupId)) {
    moveTreePane(`${PREVIEW_TILE_PREFIX}:${tab.id}`, { ...slot, pos: 'center' })
  }

  noteExplicitPreviewOpen(tab.id)
  selectRightRailTab(tab.id)
  $previewReveal.set({ id: tab.id, seq: ($previewReveal.get()?.seq ?? 0) + 1 })
}

/** Shows the page as soon as its chat does, which may still be loading. */
function showOnceVisible(page: ClosedPage): void {
  let isDone = false

  const stop = $visiblePreviewTabs.subscribe(tabs => {
    if (isDone) {
      return
    }

    const isVisible = tabs.some(({ id }) => id === page.tab.id)

    if (isVisible || !previewTabInAnyProfile(page.tab.id)) {
      isDone = true
      // The first call comes before `stop` is there.
      queueMicrotask(() => stop())
    }

    if (isVisible) {
      show(page)
    }
  })
}

/** `goTo` brings a chat to the front; false when it cannot. 'later': the page's chat cannot be reached
 *  now (a new chat that is not on screen has no address), so it stays in the history. */
export function reopenClosedPage(page: ClosedPage, goTo: (chat: ClosedPageChat) => boolean): 'later' | boolean {
  const { index, machine, profile, runtimeId, tab } = page

  if (previewTabInAnyProfile(tab.id)) {
    return false
  }

  if (!isAtHome(page)) {
    const chat = currentSessionId(tab.sessionId ?? (tab.pinned ? page.shownIn : null))

    if (!chat || !goTo({ chat, inView: getPreviewScope() === profile, machine, profile })) {
      return 'later'
    }

    rememberActiveTab(chat, tab.id)
  }

  restorePreviewTab(profile, tab, index)

  if (runtimeId) {
    setPendingRuntime(tab.id, runtimeId)
  }

  showOnceVisible(page)

  return true
}
