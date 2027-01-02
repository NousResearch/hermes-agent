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
import { noteUserClosedTabs } from './preview-agent-tab'
import { noteExplicitPreviewOpen, PREVIEW_TILE_PREFIX } from './preview-explicit'
import { $draftMachine, $pendingRuntimeByTab, currentSessionId, setPendingRuntime } from './preview-ownership'
import { normalizeProfileKey } from './profile'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  getSessionOwnerHints,
  ownerLookupSessionRows,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow
} from './session'
import { $focusedStoredSessionId } from './session-focus'
import { isSessionOwnerRoute, type SessionOwnerRoute } from './session-request-router'
import { sessionRowForOwner } from './session-row-owner'
import { getRuntimeSessionOwner } from './session-runtime-owners'

export interface ClosedPage {
  /** Its place in the agent's list. */
  index: number
  machine?: string
  /** The agent whose list, and so whose sign-ins, it was in. */
  profile: string
  /** That agent's name on its own machine, when it has another one there. */
  targetProfile?: string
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
  targetProfile?: string
}

/** The owner of chat `id` as agent `profile` has it. Copied installs list one id under several agents and
 *  machines, so the id alone says nothing; of two machines, `machine` decides. */
function chatOwner(id: string, profile: string, machine?: string): SessionOwnerRoute | undefined {
  const rows = ownerLookupSessionRows().filter(row => sessionMatchesStoredId(row, id))

  const owners = [...getSessionOwnerHints(id), ...rows.map(sessionOwnerRouteFromRow)].filter(
    owner => owner !== undefined && normalizeProfileKey(owner.profile) === profile
  )

  return owners.find(owner => owner?.connectionId === machine) ?? owners[0]
}

/** Whose page it is, as far as known when it closes. The chat decides: older versions stamped the
 *  window's machine on a tab. */
function ownerOf(tab: PreviewTab, profile: string): Pick<ClosedPage, 'machine' | 'targetProfile'> {
  const stamped = tab.connectionId?.trim() || undefined

  if (!tab.sessionId) {
    return { machine: $draftMachine.get() ?? stamped }
  }

  const owner = chatOwner(currentSessionId(tab.sessionId)!, profile, stamped)

  return { machine: owner?.connectionId ?? stamped, targetProfile: owner?.targetProfile }
}

/** The page's chat under its present id. Compression gives a chat a new id; one that another agent's chat
 *  of the same id got is not this chat's. */
export function closedPageChatId({ machine, profile, tab, targetProfile }: ClosedPage): null | string {
  const id = tab.sessionId ?? null
  const isStillListed = id && sessionRowForOwner(id, { connectionId: machine, profile, targetProfile })?.id === id

  return isStillListed ? id : currentSessionId(id)
}

/** The user closes `closing`: the Browser pages among them join the closed-tab history. Call before they close. */
export function rememberClosedPages(
  profile: string,
  tabs: readonly PreviewTab[],
  closing: ReadonlySet<string>
): void {
  const tree = $layoutTree.get()
  noteUserClosedTabs(closing)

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
      ...ownerOf(tab, profile),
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
function isAtHome(page: ClosedPage): boolean {
  const { machine, profile, runtimeId, tab } = page
  const focused = $focusedStoredSessionId.get()
  const front = focused === $selectedStoredSessionId.get() ? getRuntimeSessionOwner($activeSessionId.get() ?? '') : undefined

  const here = isSessionOwnerRoute(front)
    ? front.connectionId
    : focused
      ? chatOwner(focused, profile, machine)?.connectionId
      : $draftMachine.get()

  if (getPreviewScope() !== profile || (machine && here && machine !== here)) {
    return false
  }

  return (
    Boolean(tab.pinned) ||
    ([focused, currentSessionId(focused)].includes(closedPageChatId(page)) &&
      (!runtimeId || runtimeId === $activeSessionId.get()))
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
  const { index, machine, profile, runtimeId, tab, targetProfile } = page

  if (previewTabInAnyProfile(tab.id)) {
    return false
  }

  if (!isAtHome(page)) {
    const chat = closedPageChatId(page) ?? (tab.pinned ? currentSessionId(page.shownIn) : null)

    if (!chat || !goTo({ chat, inView: getPreviewScope() === profile, machine, profile, targetProfile })) {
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
