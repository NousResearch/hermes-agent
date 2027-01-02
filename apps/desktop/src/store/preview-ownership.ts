/**
 * PREVIEW TAB OWNERSHIP — who a preview tab belongs to.
 *
 * A tab is owned by the stored session that opened it (resolved through every
 * compression rotation), or — before that session's stored id exists — by the
 * runtime that opened it (a pending tab) or by the draft on screen (a true
 * draft tab). The drawer, agent tools and pop-out scoping all answer "whose is
 * this tab?" here; `preview.ts` owns the tab list and its storage.
 */

import { atom, computed, type ReadableAtom } from 'nanostores'

import { desktopFsRequestRouteKey } from '@/lib/desktop-fs'

import type { PreviewTab } from './preview'
import { normalizeProfileKey } from './profile'
import { roomPageOwner } from './room-views'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  $sessions,
  getSessionOwnerHint,
  sessionMatchesStoredId
} from './session'
import { $focusedStoredSessionId, $visibleChatSessions } from './session-focus'

// An ownerless tab opened while a live chat was on screen whose stored id had
// not arrived yet (the agent's open_preview right after the first send): the
// runtime it was opened under. Memory-only — runtime ids do not survive a
// relaunch. A draft opened before any send has no runtime, so its tabs carry
// no stamp and only adoptDraftPreviewTabs can take them.
export const $pendingRuntimeByTab = atom<ReadonlyMap<string, string>>(new Map())

// Auto-compression rotates a conversation's stored id (tip → next tip). The
// tabs are rekeyed onto the new tip, and the old id stays an alias so the
// window between the rotation and the focus following it cannot hide them —
// a hidden Browser's pane leaves the tree and would lose its page.
export const $rotatedSessionIds = atom<ReadonlyMap<string, string>>(new Map())

/** The stored id the draft on screen is taking. Its tabs are handed over before
 *  the selection names it, and that beat must not drop them out of the drawer:
 *  the pane would leave the layout and come back somewhere else. */
export const $adoptingDraftId = atom<null | string>(null)

/** The draft on screen (null) is, for that beat, also the chat it is becoming. */
const withAdopting = (ids: ReadonlyArray<null | string>, adoptingId: null | string) =>
  adoptingId && ids.includes(null) ? [...ids, adoptingId] : ids

/** Tab id to the tab whose page opened it: it sits beside that one, and shows wherever that one does.
 *  Memory-only; the layout remembers the place once taken. */
export const pageTabOpener = new Map<string, string>()

export function latestSessionId(
  sessionId: null | string | undefined,
  rotated: ReadonlyMap<string, string>
): null | string {
  let id = sessionId ?? null

  // Acyclic by construction (`rekeyPreviewTabsSession` only links one tip to
  // a different tip), so no chain is longer than the map.
  for (let hops = 0; id && rotated.has(id) && hops < rotated.size; hops++) {
    id = rotated.get(id)!
  }

  return id
}

/** `sessionId` resolved through every compression rotation seen so far. */
export function currentSessionId(sessionId: null | string | undefined): null | string {
  return latestSessionId(sessionId, $rotatedSessionIds.get())
}

/** The machine (gateway connection id) the new chat on screen is for. */
export const $draftMachine = atom<null | string>(null)

/** The machine a saved chat lives on, when it is known. */
export function sessionConnectionId(sessionId: null | string | undefined): string | undefined {
  if (!sessionId) {
    return undefined
  }

  const sid = currentSessionId(sessionId)

  if (!sid) {
    return undefined
  }

  const row = $sessions.get().find(session => sessionMatchesStoredId(session, sid))
  const rowConnection = row?.connection_id?.trim()

  if (rowConnection) {
    return rowConnection
  }

  return getSessionOwnerHint(sid)?.connectionId?.trim() || undefined
}

/** The machine of the chat `sessionId`; null is the new chat on screen. */
export const chatMachine = (sessionId: null | string | undefined): string | undefined =>
  sessionId ? sessionConnectionId(sessionId) : ($draftMachine.get() ?? undefined)

/** True when `tab` has no chat yet and was opened for another machine than
 *  `machine`. The same agent name on two machines is two agents, so one never sees,
 *  takes over or reads the page of the other's new chat. Once a tab names its chat,
 *  the chat decides alone: older versions stamped the window's machine on it. */
export function onOtherMachine(tab: PreviewTab, machine: null | string | undefined): boolean {
  const own = tab.connectionId?.trim()

  return tab.sessionId == null && Boolean(own) && machine != null && own !== machine
}

/** True when `sessionId`'s drawer shows `tab`: its own tabs plus every pin.
 *  With no session (a fresh draft) the true draft tabs are its own — never a
 *  runtime's pending tab, which only that runtime's drawer shows. */
function tabVisibleTo(
  tab: PreviewTab,
  sessionId: null | string,
  rotated: ReadonlyMap<string, string>,
  pending: ReadonlyMap<string, string>
): boolean {
  // The user pinned it to see it beside every chat. Seeing is all that shares:
  // an agent on another machine still cannot read or drive it (`bucketTabsFor`).
  if (tab.pinned) {
    return true
  }

  if (tab.sessionId == null && (pending.has(tab.id) || onOtherMachine(tab, $draftMachine.get()))) {
    return false
  }

  return latestSessionId(tab.sessionId, rotated) === latestSessionId(sessionId, rotated)
}

/** Who an agent tool acts for: a stored id (null = none bound yet), or the
 *  full identity of the runtime asking — its stored id, the runtime itself
 *  (the tabs it opened before that id bound are its own) and the profile it
 *  belongs to, whose bucket is the only one whose pins it may use. A bare id
 *  (no profile) is a request from the chat on screen: the viewed bucket's
 *  pins. `connectionId` is its machine, when the caller knows it. */
export type PreviewOwner =
  | null
  | string
  | {
      connectionId?: null | string
      ownOnly?: boolean
      profile?: null | string
      runtimeId: null | string
      sessionId: null | string
    }

export interface OwnerIdentity {
  /** The machine it runs on; undefined = not known. Named as in `PreviewOwner`:
   *  an identity is passed back in as an owner, and must not lose it. */
  connectionId?: string
  /** Leave out the pins of other chats: a chat tab working in the background
   *  must not reach a pinned page the user may be using in another chat. */
  ownOnly?: boolean
  /** Normalized profile whose pins the owner shares; null = the view's. */
  profile: null | string
  /** Set when a group-chat bot asks (`roomPageOwner`). */
  room?: string
  runtimeId: null | string
  sessionId: null | string
}

export function ownerIdentity(owner: PreviewOwner): OwnerIdentity {
  if (owner === null || typeof owner !== 'object') {
    return {
      connectionId: chatMachine(owner),
      profile: null,
      room: roomPageOwner(owner),
      runtimeId: null,
      sessionId: owner
    }
  }

  // Only the new chat on screen speaks for the draft's machine: another runtime
  // without a stored id is some other chat, whose machine the caller names.
  const isDraft = owner.runtimeId === null || owner.runtimeId === $activeSessionId.get()

  return {
    connectionId: owner.connectionId?.trim() || (owner.sessionId || isDraft ? chatMachine(owner.sessionId) : undefined),
    ownOnly: owner.ownOnly,
    profile: owner.profile ? normalizeProfileKey(owner.profile) || 'default' : null,
    room: roomPageOwner(owner.runtimeId, owner.sessionId),
    runtimeId: owner.runtimeId,
    sessionId: owner.sessionId
  }
}

/** True when `tab` is `who`'s own — pins aside. A stored owner matches by id
 *  through every compression rotation. An ownerless tab is one of two things,
 *  never a shared pool: a RUNTIME's pending tab (opened before its stored id
 *  bound), which only that runtime owns; or a true DRAFT tab (opened in a
 *  fresh draft before any runtime existed), which only the draft on screen
 *  owns — the primary's runtime while it has no stored id, or a request with
 *  no runtime at all. `inView`: a draft tab outside the viewed bucket belongs
 *  to no draft on screen. */
function ownsTab(tab: PreviewTab, who: OwnerIdentity, inView: boolean): boolean {
  if (tab.sessionId != null) {
    const rotated = $rotatedSessionIds.get()

    return who.sessionId != null && latestSessionId(tab.sessionId, rotated) === latestSessionId(who.sessionId, rotated)
  }

  const draftRuntime = $activeSessionId.get()
  // A request naming no runtime and no session speaks for the draft on screen.
  const runtime = who.runtimeId ?? (who.sessionId == null ? draftRuntime : null)
  const pendingRuntime = $pendingRuntimeByTab.get().get(tab.id)

  if (pendingRuntime !== undefined) {
    return runtime === pendingRuntime
  }

  return inView && who.sessionId == null && runtime === draftRuntime
}

/** `who`'s tabs in bucket `key`: its own, plus the bucket's pins when it is
 *  `who`'s profile (never under `ownOnly`). `viewKey` is the bucket on screen.
 *  A group chat's page is pinned only to be seen: that group chat's bot reaches
 *  it and no other page, and no other chat reaches it. */
export function bucketTabsFor(
  tabs: readonly PreviewTab[],
  who: OwnerIdentity,
  key: string,
  viewKey: string
): PreviewTab[] {
  const sharesPins = !who.ownOnly && key === (who.profile ?? viewKey)

  return tabs.filter(tab =>
    tab.room || who.room
      ? tab.room === who.room
      : !onOtherMachine(tab, who.connectionId) && ((tab.pinned && sharesPins) || ownsTab(tab, who, key === viewKey))
  )
}

/** The machine and profile a file opened for `sessionId` is read from and saved to. */
export function previewFileMachine(sessionId: null | string | undefined): string {
  return desktopFsRequestRouteKey({ sessionScope: { sessionId: currentSessionId(sessionId) } })
}

/** The tabs a file opened for `sessionId` may reuse. A pin is shared by every
 *  chat, but the same path on another machine is another file. */
export function tabsOnSameMachine(tabs: readonly PreviewTab[], sessionId: null | string | undefined): PreviewTab[] {
  const machine = previewFileMachine(sessionId)

  return tabs.filter(tab => !tab.pinned || previewFileMachine(tab.sessionId) === machine)
}

/** The FOCUSED selection names a session the list already holds — one being
 *  resumed — rather than a stored id no row carries yet, which can only be the
 *  active runtime's own id arriving. */
export const $selectionIsListed = computed([$focusedStoredSessionId, $sessions], (sessionId, sessions) =>
  Boolean(sessionId && sessions.some(session => sessionMatchesStoredId(session, sessionId)))
)

/** The PRIMARY's selection names such a listed session. Read from the
 *  primary's selection, never the focused split chat: a tile in front must not
 *  hide a draft primary's pending runtime tab (HADESK-1349). */
export const $primarySelectionIsListed = computed([$selectedStoredSessionId, $sessions], (sessionId, sessions) =>
  Boolean(sessionId && sessions.some(session => sessionMatchesStoredId(session, sessionId)))
)

/** What the FOCUSED session's drawer is showing for (see `$visiblePreviewTabs`). */
export interface DrawerView {
  activeRuntime: null | string
  adoptingId: null | string
  focusedIsTile: boolean
  pending: ReadonlyMap<string, string>
  rotated: ReadonlyMap<string, string>
  selectionIsListed: boolean
  sessionId: null | string
}

/** Every chat surface on screen at once, for the mounted drawer (see
 *  `$mountedPreviewTabs`). */
export interface SplitDrawerView {
  activeRuntime: null | string
  pending: ReadonlyMap<string, string>
  primarySelectionIsListed: boolean
  primaryVisible: boolean
  rotated: ReadonlyMap<string, string>
  visibleSessionIds: ReadonlyArray<null | string>
}

function drawerShowsTabFor(
  tab: PreviewTab,
  view: {
    activeRuntime: null | string
    pending: ReadonlyMap<string, string>
    primary: boolean
    primarySelectionIsListed: boolean
    rotated: ReadonlyMap<string, string>
    visibleSessionIds: ReadonlyArray<null | string>
  }
): boolean {
  const ownTab = view.visibleSessionIds.some(sessionId => tabVisibleTo(tab, sessionId, view.rotated, view.pending))

  return (
    ownTab ||
    (view.primary &&
      !view.primarySelectionIsListed &&
      tab.sessionId == null &&
      view.activeRuntime !== null &&
      view.pending.get(tab.id) === view.activeRuntime)
  )
}

/** True when the focused session's drawer shows `tab`: its own tabs and pins,
 *  plus — for the primary, never under a listed session — the tabs its runtime
 *  opened before its stored id arrived. */
export function drawerShowsTab(tab: PreviewTab, view: DrawerView): boolean {
  return drawerShowsTabFor(tab, {
    activeRuntime: view.activeRuntime,
    pending: view.pending,
    primary: !view.focusedIsTile,
    primarySelectionIsListed: view.selectionIsListed,
    rotated: view.rotated,
    visibleSessionIds: withAdopting([view.sessionId], view.adoptingId)
  })
}

/** True when any chat surface on screen shows `tab`: the own tabs and pins of
 *  every visible chat, plus — for a visible primary, never under a listed
 *  session — the tabs its runtime opened before its stored id arrived. */
export function drawerShowsTabAcrossChats(tab: PreviewTab, view: SplitDrawerView): boolean {
  return drawerShowsTabFor(tab, {
    activeRuntime: view.activeRuntime,
    pending: view.pending,
    primary: view.primaryVisible,
    primarySelectionIsListed: view.primarySelectionIsListed,
    rotated: view.rotated,
    visibleSessionIds: view.visibleSessionIds
  })
}

/** Every visible split chat's ALREADY-SHOWN tabs, with reference stability so
 *  unrelated layout edits do not re-mount panes. A brand-new preview opened by
 *  an unfocused background chat stays parked until its owner is focused so it
 *  cannot open a surprise column or take over a hidden tool panel. A tab opened
 *  by a mounted page is no surprise: it joins that page's strip. */
export function createMountedPreviewTabs(
  tabsStore: ReadableAtom<PreviewTab[]>,
  focusedTabsStore: ReadableAtom<PreviewTab[]>
): ReadableAtom<PreviewTab[]> {
  let shown: PreviewTab[] = []
  const mountedIds = new Set<string>()

  return computed(
    [
      tabsStore,
      focusedTabsStore,
      $visibleChatSessions,
      $rotatedSessionIds,
      $pendingRuntimeByTab,
      $activeSessionId,
      $primarySelectionIsListed,
      $adoptingDraftId,
      $draftMachine
    ],
    (tabs, focusedTabs, visibleChats, rotated, pending, activeRuntime, primarySelectionIsListed, adoptingId) => {
      const focusedIds = new Set(focusedTabs.map(tab => tab.id))

      for (const id of focusedIds) {
        mountedIds.add(id)
      }

      const next = tabs.filter(
        tab =>
          focusedIds.has(tab.id) ||
          ((mountedIds.has(tab.id) || mountedIds.has(pageTabOpener.get(tab.id) ?? '')) &&
            drawerShowsTabAcrossChats(tab, {
              activeRuntime,
              pending,
              primarySelectionIsListed,
              primaryVisible: visibleChats.primaryVisible,
              rotated,
              visibleSessionIds: withAdopting(visibleChats.sessionIds, adoptingId)
            }))
      )

      mountedIds.clear()

      for (const tab of next) {
        mountedIds.add(tab.id)
      }

      if (next.length === shown.length && next.every((tab, index) => tab === shown[index])) {
        return shown
      }

      shown = next

      return next
    }
  )
}

/** Composer target for flushing annotations from `tabId`: an unpinned tab owned
 *  by a visible split chat routes back to its owner's composer even if the
 *  pointer brushed across a sibling split on the way to the page; shared pins
 *  stay on the active composer. */
export function previewTabComposerTarget(tabs: readonly PreviewTab[], tabId: string | undefined): string {
  if (!tabId) {
    return 'active'
  }

  const tab = tabs.find(item => item.id === tabId)

  if (!tab || tab.pinned || !tab.sessionId) {
    return 'active'
  }

  const owner = currentSessionId(tab.sessionId)

  if (!owner) {
    return 'active'
  }

  const visible = $visibleChatSessions.get()

  if (visible.primaryVisible && currentSessionId($selectedStoredSessionId.get()) === owner) {
    return 'main'
  }

  const tileId = visible.sessionIds.find(id => id != null && currentSessionId(id) === owner)

  return tileId ? `tile:${tileId}` : 'active'
}
export function setPendingRuntime(tabId: string, runtimeId: null | string): void {
  const current = $pendingRuntimeByTab.get()

  if ((current.get(tabId) ?? null) === runtimeId) {
    return
  }

  const next = new Map(current)

  if (runtimeId) {
    next.set(tabId, runtimeId)
  } else {
    next.delete(tabId)
  }

  $pendingRuntimeByTab.set(next)
}

/** `runtimeId`'s session state was dropped before its stored id bound: its
 *  tabs are plain ownerless tabs again, which the next draft's first send
 *  adopts. Omitted = every runtime (all session states were dropped). */
export function forgetPendingRuntimeTabs(runtimeId?: string): void {
  const pending = $pendingRuntimeByTab.get()

  if ([...pending.values()].some(runtime => runtimeId === undefined || runtime === runtimeId)) {
    $pendingRuntimeByTab.set(
      new Map(runtimeId === undefined ? [] : [...pending].filter(([, runtime]) => runtime !== runtimeId))
    )
  }
}
