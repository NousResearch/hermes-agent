import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo } from 'react'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import { type IndexedChat, mergeChatItems } from '@/app/artifacts/item-index-snapshot'
import { $artifactIgnoreRules } from '@/store/artifact-ignore'
import { $activeConnectionId } from '@/store/connections'
import { $itemHistory, EMPTY_HISTORY, loadOlderItems, refreshAllItems } from '@/store/item-history'
import { $itemIndex, INDEXED_CHAT_WINDOW, ownerIndex, ownerItems, ownerKeyOf, peekOwnerIndex } from '@/store/item-index'

/** An index older than this is checked again when its page opens or the window regains focus. */
const STALE_AFTER_MS = 30_000

export interface ItemIndexView {
  /** Every indexed item, newest first. */
  items: ArtifactRecord[]
  chats: Record<string, IndexedChat>
  /** When the list was last checked; null before the first check finished. */
  checkedAt: null | number
  refreshing: boolean
  error: unknown
  refresh: () => Promise<void>
  history: ItemHistoryView
}

/** How far back the items reach, and how to look further. */
export interface ItemHistoryView {
  /** Chats looked through so far, recent and older. */
  chats: number
  /** Older chats exist that were not looked through. */
  more: boolean
  loading: boolean
  progress: null | { done: number; total: number }
  /** The list of older chats could not be loaded whole. */
  failed: boolean
  /** Which ask failed: Try again repeats that one. */
  failedOp: 'load' | 'refresh' | null
  /** Chats whose items could not be read, recent and older. */
  unread: number
  loadOlder: () => Promise<void>
  /** Repeat the ask that failed: a failed refresh must not skip its page 1 by loading the next page. */
  retry: () => Promise<void>
}

/** The active owner's item index, painted from what is kept and checked again on open and on focus
 *  when it is older than {@link STALE_AFTER_MS}, or when this window has not listed the chats yet: what is kept
 *  does not say how many there are. */
export function useItemIndex({ autoRefresh = true }: { autoRefresh?: boolean } = {}): ItemIndexView {
  const owner = ownerKeyOf(useStore($activeConnectionId))
  const ignore = useStore($artifactIgnoreRules)
  const index = useStore($itemIndex)[owner] ?? peekOwnerIndex(owner)
  const older = useStore($itemHistory)[owner] ?? EMPTY_HISTORY

  useEffect(() => {
    ownerIndex(owner)

    if (!autoRefresh) {
      return
    }

    const refreshIfStale = () => {
      const { listed, snapshot } = ownerIndex(owner)
      const { checkedAt } = snapshot

      if (listed === undefined || checkedAt === null || Date.now() - checkedAt > STALE_AFTER_MS) {
        void refreshAllItems()
      }
    }

    refreshIfStale()
    window.addEventListener('focus', refreshIfStale)

    return () => window.removeEventListener('focus', refreshIfStale)
  }, [autoRefresh, owner])

  const snapshot = useMemo(() => {
    const chats = { ...older.chats, ...index.snapshot.chats }

    // Before the first transcript read, the recent entry contains only what just streamed.
    // A completed read has a marker and replaces history, including any removed items.
    for (const [key, recent] of Object.entries(index.snapshot.chats)) {
      const prior = older.chats[key]

      if (prior && recent.marker === null) {
        chats[key] = { ...recent, title: prior.title, items: mergeChatItems(prior.items, recent.items) }
      }
    }

    return { ...index.snapshot, chats }
  }, [index.snapshot, older.chats])

  // Until this window has listed the chats, a full recent window is taken to have older ones behind it.
  const olderExist =
    index.listed === undefined
      ? Object.keys(index.snapshot.chats).length >= INDEXED_CHAT_WINDOW
      : (index.listed ?? 0) > INDEXED_CHAT_WINDOW

  const items = useMemo(() => ownerItems(snapshot, ignore), [ignore, snapshot])
  const refresh = useCallback(() => refreshAllItems(), [])
  const loadOlder = useCallback(() => loadOlderItems(), [])

  return {
    items,
    chats: snapshot.chats,
    checkedAt: index.snapshot.checkedAt,
    refreshing: index.refreshing,
    error: index.error,
    refresh,
    history: {
      chats: Object.keys(snapshot.chats).length,
      more: older.pages > 0 ? !older.complete : olderExist,
      loading: older.loading,
      progress: older.progress,
      failed: Boolean(older.error),
      failedOp: older.failedOp,
      unread: index.failures.length + older.failures.length,
      loadOlder,
      retry: () => (older.failedOp === 'refresh' ? refreshAllItems() : loadOlderItems())
    }
  }
}
