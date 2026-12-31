/**
 * A chat under an expanded page (tree/expanded-pane.ts) that starts to wait for
 * the user gets its layout back: its card is hidden and inert there, and the
 * turn would wait unseen.
 *
 * Read from the one "this chat waits for the user" state (session-card-wait.ts),
 * so a new kind of card needs nothing here. A chat that already waited when the
 * page was expanded stays covered until it asks for something new.
 */

import { $expandedPane, restoreExpandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { isPaneVisible } from '@/components/pane-shell/tree/store'
import { $approvalRequests } from '@/store/prompts'
import { $activeSessionId } from '@/store/session'
import { $userRequest } from '@/store/session-card-wait'
import { TILE_PANE_PREFIX } from '@/store/session-focus'
import { $runtimeStatus, $sessionTiles } from '@/store/session-states'

/** The pane showing this chat, unless it is behind another tab or not open. */
function shownPaneOf(runtimeId: string): null | string {
  const tile = $sessionTiles.get().find(item => item.runtimeId === runtimeId)
  const paneId = tile ? TILE_PANE_PREFIX + tile.storedSessionId : 'workspace'

  return (tile || runtimeId === $activeSessionId.get()) && isPaneVisible(paneId) ? paneId : null
}

/** Focus stays where it is, in the page too. Chats that do not fit are scrolled sideways, so the one
 *  that asks is brought into view. */
function uncover(paneId: null | string): void {
  if (!paneId || !$expandedPane.get() || !isPaneVisible(paneId)) {
    return
  }

  restoreExpandedPane()
  requestAnimationFrame(() =>
    document
      .querySelector(`[data-tree-group][data-zone-pane="${CSS.escape(paneId)}"]`)
      ?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  )
}

/** Chats that asked before anything here showed them: a tile learns its runtime id late. */
const unplaced = new Set<string>()

/** An approval read back from the gateway is parked without the turn's own flag. */
const waits = (runtimeId: string) =>
  Boolean($runtimeStatus.get()[runtimeId]?.needsInput || $approvalRequests.get()[runtimeId])

const isPlaced = (runtimeId: string) =>
  runtimeId === $activeSessionId.get() || $sessionTiles.get().some(tile => tile.runtimeId === runtimeId)

function noteRequest(runtimeId: string): void {
  if (isPlaced(runtimeId)) {
    uncover(shownPaneOf(runtimeId))
  } else {
    unplaced.add(runtimeId)
  }
}

function placeRequests(): void {
  for (const runtimeId of unplaced) {
    if (!waits(runtimeId)) {
      unplaced.delete(runtimeId)
    } else if (isPlaced(runtimeId)) {
      unplaced.delete(runtimeId)
      uncover(shownPaneOf(runtimeId))
    }
  }
}

/** Call once from the preview tiles' root. */
export function watchCoveredChatRequests(): void {
  $runtimeStatus.listen((now, before) => {
    for (const [runtimeId, status] of Object.entries(now)) {
      if (status.needsInput && !before[runtimeId]?.needsInput) {
        noteRequest(runtimeId)
      }
    }
  })

  $userRequest.listen(request => {
    if (request && 'paneId' in request) {
      uncover(request.paneId)
    } else if (request && waits(request.sessionId)) {
      noteRequest(request.sessionId)
    }
  })

  $sessionTiles.listen(placeRequests)
  $activeSessionId.listen(placeRequests)
}
