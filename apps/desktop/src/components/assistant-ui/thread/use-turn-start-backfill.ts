import { type RefObject, useEffect, useRef } from 'react'

import type { MessageGroup } from './list'

/** Pages read on their own per opened chat. Past it "Show earlier" stays the way back, so a chat
 *  that holds no prompt at all (a routine's run) is never read whole. */
export const TURN_START_MAX_PAGES = 4

/**
 * Page back to the prompt the newest turn answers.
 *
 * A chat opens on a fixed number of rows. A turn with more tool rows than that filled the whole page,
 * so the chat opened mid-turn, with the question nowhere on screen (#175109). The first page still
 * paints at once; this then takes the same step as "Show earlier", which keeps the reading position.
 */
export function useTurnStartBackfill({
  expandWindow,
  groups,
  growWindow,
  isHistorical,
  olderAvailable,
  paneVisible,
  sessionKey,
  structure,
  tick,
  windowRequestRef
}: {
  expandWindow: unknown
  groups: readonly MessageGroup[]
  growWindow: () => Promise<void>
  /** The pane shows a page of older history, not the live transcript. */
  isHistorical: boolean
  olderAvailable: boolean
  paneVisible: boolean
  sessionKey?: null | string
  structure: string
  /** Bumped when a paging step ends. */
  tick: number
  windowRequestRef: RefObject<object | null>
}): void {
  const triedRef = useRef<{ expandWindow: unknown; pages: number; sessionKey?: null | string; structure: string }>(null)

  const midTurn =
    paneVisible &&
    !isHistorical &&
    olderAvailable &&
    groups.length > 0 &&
    !groups.some(group => group.kind === 'turn')

  // oxlint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- records what was tried, mirrors nothing
  useEffect(() => {
    if (!midTurn || windowRequestRef.current) {
      return
    }

    const tried = triedRef.current?.sessionKey === sessionKey ? triedRef.current : null
    const sameRows = tried?.structure === structure

    // A step that added nothing is not repeated until the rows or the route it reads from change: before the
    // chat is bound to its runtime every step ends at once, and an unreachable gateway fails each one.
    if ((sameRows && tried?.expandWindow === expandWindow) || (tried?.pages ?? 0) >= TURN_START_MAX_PAGES) {
      return
    }

    triedRef.current = { expandWindow, pages: (tried?.pages ?? 0) + (sameRows ? 0 : 1), sessionKey, structure }
    void growWindow()
  }, [expandWindow, growWindow, midTurn, sessionKey, structure, tick, windowRequestRef])
}
