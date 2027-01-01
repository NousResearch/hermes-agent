import { useStore } from '@nanostores/react'
import { useCallback, useEffect } from 'react'

import { $activeConnectionId } from '@/store/connections'
import {
  $libraryItems,
  type LibraryItems,
  libraryItemsOf,
  ownerKeyOf,
  refreshLibraryItems,
  showWaitingLibraryItems
} from '@/store/library-items'

/** A list older than this is asked for again when the window regains focus. */
const STALE_AFTER_MS = 30_000

export interface LibraryItemsView extends LibraryItems {
  refresh: () => Promise<void>
  showWaiting: () => void
}

/** The active gateway's list of what Hermes made. It paints from what is kept; `ask` also asks the gateway when
 *  the page opens, and again when the window comes back to a list that has gone stale. */
export function useLibraryItems({ ask = true }: { ask?: boolean } = {}): LibraryItemsView {
  const owner = ownerKeyOf(useStore($activeConnectionId))
  const list = useStore($libraryItems)[owner] ?? libraryItemsOf(owner)

  useEffect(() => {
    if (!ask) {
      return
    }

    void refreshLibraryItems('asked', owner)

    const onFocus = () => {
      if (Date.now() - (libraryItemsOf(owner).checkedAt ?? 0) > STALE_AFTER_MS) {
        void refreshLibraryItems('noticed', owner)
      }
    }

    window.addEventListener('focus', onFocus)

    return () => window.removeEventListener('focus', onFocus)
  }, [ask, owner])

  const refresh = useCallback(() => refreshLibraryItems('asked', owner), [owner])
  const showWaiting = useCallback(() => showWaitingLibraryItems(owner), [owner])

  return { ...list, refresh, showWaiting }
}
