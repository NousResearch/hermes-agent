import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $layoutTree, isPaneVisible } from '@/components/pane-shell/tree/store'

import { sessionNeedsInput } from '../session-card-wait'
import { $focusedTreePaneId, TILE_PANE_PREFIX } from '../session-focus'
import {
  $draftSessionIds,
  $sessionStates,
  $sessionTiles,
  evictClosedTile,
  focusOpenSession,
  openSessionTile,
  saveTiles,
  type SessionTile,
  type SessionTileWorkspaceScope
} from '../session-states'
import { orderTilesByTree } from '../session-tile-order'
import { $portalShell } from '../shell-variant'

/** Keep a closed split stacked across profile switches. The live tree remembers
 *  the merge, but tiles pruned on a switch are re-adopted from their dock hints. */
export function rememberSessionTileStack(active: string) {
  const tree = $layoutTree.get()
  const group = tree && findGroupOfPane(tree, active)
  const tiles = $sessionTiles.get()

  if (!group || !tiles.length) {
    return
  }

  const anchor = group.panes.includes('workspace') ? 'workspace' : active
  const inGroup = (paneId?: null | string) => Boolean(paneId && group.panes.includes(paneId))
  const externalHint =
    anchor === 'workspace'
      ? undefined
      : tiles.find(tile => {
          const id = `${TILE_PANE_PREFIX}${tile.storedSessionId}`

          return group.panes.includes(id) && !inGroup(tile.anchor) && !inGroup(tile.before)
        })
  const stacked = tiles.map<SessionTile>(tile => {
    const id = `${TILE_PANE_PREFIX}${tile.storedSessionId}`

    if (!group.panes.includes(id)) {
      return tile
    }

    if (id === anchor) {
      // When the surviving anchor tile itself pointed into the merged group, lift an external
      // dock hint onto it (or 'workspace') so re-adoption never sees a dock-anchor cycle.
      return inGroup(tile.anchor) || inGroup(tile.before)
        ? {
            ...tile,
            anchor: externalHint?.anchor ?? 'workspace',
            before: externalHint?.before,
            dir: externalHint?.dir ?? 'right'
          }
        : tile
    }

    return { ...tile, anchor, before: undefined, dir: 'center' }
  })

  saveTiles(orderTilesByTree(tree, stacked) ?? stacked)
}

/** The sidebar owns pointer focus by click time; the remembered chat, not the
 *  hovered strip, is the destination. A single chat strip still spends main. */
export function focusSidebarSession(storedSessionId: string, scope: SessionTileWorkspaceScope): 'main' | 'tile' | null {
  const focused = focusOpenSession(storedSessionId, scope)

  if (focused) {
    return focused
  }

  const pane = $focusedTreePaneId.get()

  if (!$portalShell.get() || scope.workspaceMode !== 'sessions' || !pane?.startsWith(TILE_PANE_PREFIX)) {
    return null
  }

  const tree = $layoutTree.get()
  const main = tree && findGroupOfPane(tree, 'workspace')
  const tiles = $sessionTiles.get()
  const previousId = pane.slice(TILE_PANE_PREFIX.length)
  const previous = tiles.find(tile => tile.storedSessionId === previousId)

  if (!main || !previous || previous.workspaceMode === 'bots' || !isPaneVisible(pane)) {
    return null
  }

  if (
    main.panes.includes(pane) &&
    !tiles.some(tile => {
      const id = `${TILE_PANE_PREFIX}${tile.storedSessionId}`

      return !main.panes.includes(id) && isPaneVisible(id)
    })
  ) {
    return null
  }

  // Adopt before removing the old tab: removing the lone tab first collapses
  // its split, losing the target, its size and its neighbours.
  openSessionTile(storedSessionId, 'center', pane, pane, scope)
  const next = $sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId)

  if (!next || focusOpenSession(storedSessionId, scope) !== 'tile') {
    return null
  }

  if (!keepSessionTab(previous)) {
    replaceSessionSlot(tiles, previous, next)
  }

  return 'tile'
}

// Never silently close a running/blocked chat or strand an unsent draft.
function keepSessionTab({ runtimeId, storedSessionId }: SessionTile) {
  const state = runtimeId ? $sessionStates.get()[runtimeId] : undefined

  return (
    state?.busy ||
    state?.awaitingResponse ||
    (runtimeId && sessionNeedsInput(state, runtimeId)) ||
    $draftSessionIds.get().includes(storedSessionId)
  )
}

// Keep the old slot's persisted dock (not its owner or runtime), including
// other splits docked against it. Switching chats is not a closed-tab entry.
function replaceSessionSlot(tiles: SessionTile[], previous: SessionTile, next: SessionTile) {
  const pane = `${TILE_PANE_PREFIX}${previous.storedSessionId}`
  const replacement = `${TILE_PANE_PREFIX}${next.storedSessionId}`
  saveTiles(
    tiles.map(tile => {
      if (tile === previous) {
        return { ...next, anchor: previous.anchor, before: previous.before, dir: previous.dir }
      }

      if (tile.anchor !== pane && tile.before !== pane) {
        return tile
      }

      return {
        ...tile,
        anchor: tile.anchor === pane ? replacement : tile.anchor,
        before: tile.before === pane ? replacement : tile.before
      }
    })
  )
  evictClosedTile(previous)
}
