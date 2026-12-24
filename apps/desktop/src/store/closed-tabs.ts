/**
 * ⌘⇧T's ONE closed-tab history: a LIFO of closed chat tiles AND closed
 * side/tool panes (Files, Review, Overview, Terminal, Logs, plugin panes), so
 * reopen brings back whatever was closed last — not an older chat behind a
 * pane closed a moment ago.
 *
 * Keyed PER TILE SCOPE (profile/backend) like the tiles themselves, so ⌘⇧T
 * after a profile switch never resurrects the other profile's session.
 * session-states owns that scope and binds it here.
 */
import { onTabPaneClosed } from '@/components/pane-shell/tree/pane-handlers'
import { PRESET_EXCLUDED_PANE_PREFIXES } from '@/components/pane-shell/tree/preset-tree'
import { isPaneVisible, reopenTreePane } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'

import { recordDislike } from './desktop-metrics'
import type { SessionTile } from './session-states'

export type ClosedTab = { kind: 'pane'; paneId: string } | { kind: 'tile'; tile: SessionTile }

export const CLOSED_TAB_LIMIT = 50

const stacksByScope: Record<string, ClosedTab[]> = {}
let currentScope = (): string => ''

export function bindClosedTabScope(scope: () => string): void {
  currentScope = scope
}

export function dropClosedTabs(scope: string): void {
  delete stacksByScope[scope]
}

export function pushClosedTab(entry: ClosedTab): void {
  const scope = currentScope()
  const sameEntry = (e: ClosedTab) =>
    entry.kind === 'pane'
      ? e.kind === 'pane' && e.paneId === entry.paneId
      : e.kind === 'tile' && e.tile.storedSessionId === entry.tile.storedSessionId

  // Closing the same thing again moves it to the top rather than stacking a duplicate.
  stacksByScope[scope] = [...(stacksByScope[scope] ?? []).filter(e => !sameEntry(e)), entry].slice(-CLOSED_TAB_LIMIT)
}

const paneData = (paneId: string) =>
  registry.getArea('panes').find(c => c.id === paneId)?.data as { hideOnly?: boolean } | undefined

/** A tab Close worth undoing as a PANE. Chat/preview/route tiles are excluded:
 *  a session tile records its own richer entry (placement + owner) through
 *  closeSessionTile, and preview/route tiles unregister on close. The
 *  workspace and hide-only chrome (sessions / Bots) never leave. Checked
 *  BEFORE the close runs, while the pane is still registered. */
function recordClosedPane(paneId: string): void {
  const data = paneData(paneId)

  if (
    !data ||
    data.hideOnly ||
    paneId === 'workspace' ||
    PRESET_EXCLUDED_PANE_PREFIXES.some(prefix => paneId.startsWith(prefix))
  ) {
    return
  }

  pushClosedTab({ kind: 'pane', paneId })
}

onTabPaneClosed(recordClosedPane)

/** Reopen a closed pane through its owning store's opener + reveal, so
 *  `$fileBrowserOpen` / `$reviewOpen` / `$terminalTakeover` / … stay truthful.
 *  False (skip to the next entry) when it is already back on screen or no
 *  longer registered. */
function reopenClosedPane(paneId: string): boolean {
  if (!paneData(paneId) || isPaneVisible(paneId)) {
    return false
  }

  reopenTreePane(paneId)

  return true
}

/** Pop entries until one reopens. `reopenTile` owns the session-tile half
 *  (session-states) and returns false for a tile that is already live. */
export function reopenLastClosedTab(reopenTile: (tile: SessionTile) => boolean): void {
  const stack = stacksByScope[currentScope()] ?? []

  for (let entry = stack.pop(); entry; entry = stack.pop()) {
    if (entry.kind === 'pane' ? reopenClosedPane(entry.paneId) : reopenTile(entry.tile)) {
      recordDislike('undo', 'closed_tab')

      return
    }
  }
}
