/**
 * ⌘⇧T's ONE closed-tab history: closed chat tiles, Browser pages AND side/tool panes
 * (Files, Review, Overview, Terminal, Logs, plugin panes), so reopen brings
 * back whatever was closed last — not an older chat behind a pane closed a
 * moment ago.
 *
 * Two stacks, one order. Chat tiles are keyed PER TILE SCOPE (profile/backend)
 * like the tiles themselves, so ⌘⇧T after a profile switch never resurrects the
 * other profile's session; session-states owns that scope and binds it here.
 * Panes follow the SHARED window layout (the tree and the stores behind it are
 * not per profile), so they live in one stack. A monotonic `seq` lets undo take
 * the newest entry from either.
 *
 * An entry means "closed and still closed": reopening the thing by ANY route
 * (its toggle, ⌘G, re-enabling a plugin, opening the chat again) drops it, so
 * a stale entry never spends a ⌘⇧T or holds a slot under the cap.
 */
import { backendScopeKey } from '@hermes/shared'
import type { ReadableAtom } from 'nanostores'

import { findGroup, findGroupOfPane } from '@/components/pane-shell/tree/model'
import { onTabPaneClose, paneCloser, paneOpener } from '@/components/pane-shell/tree/pane-handlers'
import { PRESET_EXCLUDED_PANE_PREFIXES } from '@/components/pane-shell/tree/preset-tree'
import {
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $userPlacedPanes,
  isPaneVisible,
  moveTreePane,
  reopenTreePane,
  revealTreePane
} from '@/components/pane-shell/tree/store'
import { $pluginDecisions, setPluginEnabled } from '@/contrib/plugins-store'
import { registry } from '@/contrib/registry'

import { recordDislike } from './desktop-metrics'
import { type ClosedPage, closedPageChatId } from './preview-closed-page'
import { currentSessionId } from './preview-ownership'
import { normalizeProfileKey } from './profile'
import { type AgentRename, renameTileOwner } from './profile-owner-rename'
import { isSessionOwnerRoute, type SessionOwnerScope } from './session-request-router'
import { type ClosedOwner, ownsClosed } from './session-row-owner'
import type { SessionTile } from './session-states'
import { ownerProfileKey } from './session-tile-identity'

type PaneEntry = {
  kind: 'pane'
  paneId: string
  /** The single-pane plugin this Close disabled — undo re-enables it. */
  pluginId?: string
  /** Where the pane sat, for a user-placed pane whose Close removed it from the tree. */
  slot?: { before: null | string; groupId: string }
}

type PageEntry = ClosedPage & { kind: 'page' }

export type ClosedTab = PageEntry | PaneEntry | { kind: 'tile'; tile: SessionTile }

type Stamped = ClosedTab & { seq: number }
type StampedPane = PaneEntry & { seq: number }

export const CLOSED_TAB_LIMIT = 50

let seq = 0
let paneStack: StampedPane[] = []
// No prototype: a scope is a profile name, and one named `constructor` must miss (#170894).
const tileStacks: Record<string, Stamped[]> = Object.create(null)
let currentScope = (): string => ''

const entryKey = (entry: ClosedTab) =>
  entry.kind === 'tile' ? `tile ${entry.tile.storedSessionId}` : entry.kind === 'pane' ? entry.paneId : entry.tab.id

const sameEntry = (a: ClosedTab, b: ClosedTab) => a.kind === b.kind && entryKey(a) === entryKey(b)

export function pushClosedTab(entry: ClosedTab): void {
  // Closing the same thing again moves it to the top rather than stacking a duplicate.
  const push = <T extends Stamped>(stack: T[] = [], top: T) =>
    [...stack.filter(e => !sameEntry(entry, e)), top].slice(-CLOSED_TAB_LIMIT)

  if (entry.kind === 'pane') {
    paneStack = push(paneStack, { ...entry, seq: ++seq })
  } else {
    tileStacks[currentScope()] = push(tileStacks[currentScope()], { ...entry, seq: ++seq })
  }
}

/** The machine and agent a closed page belongs to. */
const pageScope = ({ machine, profile }: ClosedPage) => backendScopeKey(machine, profile)

/** `change` gives each closed page as it is now, or null when it goes. */
export function changeClosedPages(change: (page: ClosedPage) => ClosedPage | null): void {
  for (const [key, stack] of Object.entries(tileStacks)) {
    tileStacks[key] = stack.flatMap((entry): Stamped[] => {
      const page = entry.kind === 'page' ? change(entry) : null

      return entry.kind !== 'page' ? [entry] : page ? [{ ...entry, ...page }] : []
    })
  }
}

/** A chat tab's owner, to compare as a closed page's. */
const closedOwner = (owner: SessionOwnerScope): ClosedOwner => {
  const route = isSessionOwnerRoute(owner) ? owner : undefined

  return { machine: route?.connectionId, profile: ownerProfileKey(owner) ?? '', targetProfile: route?.targetProfile }
}

/** A deleted chat has nothing to come back to: its closed tab and its closed pages go. `owner` keeps
 *  the chat with the same id that another agent or machine has. */
export function dropClosedChat(ids: readonly string[], owner?: SessionOwnerScope): void {
  const gone = new Set(ids.flatMap(id => [id, currentSessionId(id)]))
  const route = isSessionOwnerRoute(owner) ? owner : undefined
  const names = route ? [route.profile, route.targetProfile] : [owner]
  // A chat tab without an owner of its own belongs to the agent whose history it is in.
  const scopes = new Set(
    names.filter(name => typeof name === 'string').map(name => backendScopeKey(route?.connectionId, name))
  )

  const isOwn = (tile: SessionTile, scope: string) => {
    const tileOwner = tile.ownerRoute ?? tile.ownerProfile

    return !owner || (tileOwner ? ownsClosed(owner, closedOwner(tileOwner)) : scopes.has(scope))
  }

  changeClosedPages(page => (gone.has(closedPageChatId(page)) && ownsClosed(owner, page) ? null : page))

  for (const [scope, stack] of Object.entries(tileStacks)) {
    tileStacks[scope] = stack.filter(
      entry =>
        entry.kind !== 'tile' || !gone.has(currentSessionId(entry.tile.storedSessionId)) || !isOwn(entry.tile, scope)
    )
  }
}

/** A removed profile's chats go, from its own scope and from a shared one; the pane history stays. */
export function dropClosedTabs(scope: string, owned: (tile: SessionTile) => boolean = () => false): void {
  delete tileStacks[scope]

  for (const [key, stack] of Object.entries(tileStacks)) {
    tileStacks[key] = stack.filter(entry =>
      entry.kind === 'page' ? pageScope(entry) !== scope : entry.kind !== 'tile' || !owned(entry.tile)
    )
  }
}

/** A renamed profile's closed chats reopen under the new name. */
export function renameClosedTabs(rename: AgentRename): void {
  const from = backendScopeKey(rename.connectionId, rename.from)
  const to = backendScopeKey(rename.connectionId, rename.to)

  for (const [key, stack] of Object.entries(tileStacks)) {
    tileStacks[key] = stack.map(entry =>
      entry.kind === 'tile' ? { ...entry, tile: renameTileOwner(entry.tile, rename) } : entry
    )
  }

  changeClosedPages(page => {
    const renamed = normalizeProfileKey(rename.to) || 'default'
    const isTarget = page.targetProfile && backendScopeKey(page.machine, page.targetProfile) === from

    return {
      ...page,
      profile: pageScope(page) === from ? renamed : page.profile,
      targetProfile: isTarget ? renamed : page.targetProfile
    }
  })

  if (tileStacks[from]) {
    tileStacks[to] = [...(tileStacks[to] ?? []), ...tileStacks[from]]
    delete tileStacks[from]
  }
}

const paneData = (paneId: string) =>
  registry.getArea('panes').find(c => c.id === paneId)?.data as { hideOnly?: boolean } | undefined

/** Open = registered, in the tree, and neither dismissed nor hidden. Fronting
 *  is not required: a reopened pane stacked behind a sibling is still open. */
function isPaneOpen(paneId: string): boolean {
  const tree = $layoutTree.get()

  return Boolean(
    paneData(paneId) &&
    tree &&
    findGroupOfPane(tree, paneId) &&
    !$dismissedPanes.get().has(paneId) &&
    !$hiddenTreePanes.get().has(paneId)
  )
}

/**
 * Chat/preview/route tiles are excluded: a session tile records its own richer
 * entry (placement + owner) through closeSessionTile, and preview/route tiles
 * unregister on close. The workspace and hide-only chrome (sessions / Bots)
 * never leave. Read BEFORE the close (a closer may unregister the pane);
 * recorded AFTER it, and only if the pane really closed.
 */
function recordTabClose(paneId: string, close: () => void): void {
  const data = paneData(paneId)

  if (
    !data ||
    data.hideOnly ||
    paneId === 'workspace' ||
    PRESET_EXCLUDED_PANE_PREFIXES.some(prefix => paneId.startsWith(prefix))
  ) {
    close()

    return
  }

  const source = registry.getArea('panes').find(c => c.id === paneId)?.source
  const tree = $layoutTree.get()
  const group = tree ? findGroupOfPane(tree, paneId) : null
  const before = group ? (group.panes[group.panes.indexOf(paneId) + 1] ?? null) : null

  close()

  if (isPaneOpen(paneId)) {
    return
  }

  const pluginId = source?.startsWith('plugin:') ? source.slice('plugin:'.length) : undefined

  pushClosedTab({
    kind: 'pane',
    paneId,
    ...(pluginId && !paneData(paneId) && $pluginDecisions.get()[pluginId] === false ? { pluginId } : {}),
    ...(group ? { slot: { before, groupId: group.id } } : {})
  })
}

onTabPaneClose(recordTabClose)

function dropReopenedPanes(): void {
  if (paneStack.some(e => isPaneOpen(e.paneId))) {
    paneStack = paneStack.filter(e => !isPaneOpen(e.paneId))
  }
}

for (const store of [$layoutTree, $dismissedPanes, $hiddenTreePanes]) {
  store.listen(dropReopenedPanes)
}

registry.subscribeArea('panes', dropReopenedPanes)

/** session-states binds its visible tile scope and live tiles: a chat opened
 *  again by hand leaves the history. */
export function bindClosedTabScope(
  scope: () => string,
  $tiles: ReadableAtom<readonly { storedSessionId: string }[]>
): void {
  currentScope = scope
  $tiles.listen(tiles => {
    const stack = tileStacks[currentScope()]
    const live = new Set(tiles.map(t => t.storedSessionId))

    if (stack?.some(e => e.kind === 'tile' && live.has(e.tile.storedSessionId))) {
      tileStacks[currentScope()] = stack.filter(e => e.kind !== 'tile' || !live.has(e.tile.storedSessionId))
    }
  })
}

/** A user-placed pane its Close took out of the tree goes back to its slot
 *  (when that group survives) instead of its default placement. */
function restoreSlot(paneId: string, slot: PaneEntry['slot']): void {
  const tree = $layoutTree.get()

  if (slot && tree && $userPlacedPanes.get().has(paneId) && !findGroupOfPane(tree, paneId)) {
    if (findGroup(tree, slot.groupId)) {
      moveTreePane(paneId, { before: slot.before, groupId: slot.groupId, pos: 'center' })
    }
  }
}

/**
 * Reopen a closed pane through its owning store's opener + reveal, so
 * `$fileBrowserOpen` / `$reviewOpen` / `$terminalTakeover` / `$logsOpen` stay
 * truthful. A pane whose Close unregistered it comes back through its opener
 * (Logs) or by re-enabling the plugin that Close disabled. False (skip to the
 * next entry) when nothing can bring it back, or when its visibility gate keeps
 * it hidden (Files / Review with no folder, Overview outside Portal) — then its
 * store is closed again, so it doesn't pop up later.
 */
function reopenClosedPane({ paneId, pluginId, slot }: PaneEntry): boolean {
  if (isPaneOpen(paneId)) {
    return false
  }

  if (!paneData(paneId)) {
    if (pluginId && $pluginDecisions.get()[pluginId] === false) {
      void setPluginEnabled(pluginId, true).then(() => revealTreePane(paneId))

      return true
    }

    if (!paneOpener(paneId)) {
      return false
    }
  }

  restoreSlot(paneId, slot)
  reopenTreePane(paneId)

  if ($hiddenTreePanes.get().has(paneId)) {
    paneCloser(paneId)?.()

    return false
  }

  return isPaneVisible(paneId)
}

/** Pop the newest entry across both stacks until one reopens. `reopenTile`
 *  owns the session-tile half (session-states) and returns false for a tile
 *  that is already live. `reopenPage` answers 'later' for a page whose chat
 *  cannot be reached now: it keeps its place. */
export function reopenLastClosedTab(
  reopenTile: (tile: SessionTile) => boolean,
  reopenPage: (page: ClosedPage) => 'later' | boolean
): void {
  const scope = currentScope()
  const kept: Stamped[] = []

  const reopen = (entry: Stamped) => {
    const reopened =
      entry.kind === 'pane'
        ? reopenClosedPane(entry)
        : entry.kind === 'page'
          ? reopenPage(entry)
          : reopenTile(entry.tile)

    if (reopened === 'later') {
      kept.unshift(entry)
    }

    return reopened === true
  }

  for (;;) {
    const tiles = (tileStacks[scope] ??= [])
    const entry = (paneStack.at(-1)?.seq ?? -1) > (tiles.at(-1)?.seq ?? -1) ? paneStack.pop() : tiles.pop()

    const reopened = entry ? reopen(entry) : false

    if (reopened) {
      recordDislike('undo', 'closed_tab')
    }

    if (reopened || !entry) {
      tileStacks[scope] = [...(tileStacks[scope] ?? []), ...kept]

      return
    }
  }
}
