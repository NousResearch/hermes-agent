import { useStore } from '@nanostores/react'
import { createContext, type RefObject, useCallback, useContext, useEffect, useMemo, useState } from 'react'

import { $activeConnectionId } from '@/store/connections'
import { ownerKeyOf } from '@/store/item-index'
import {
  $libraryKeep,
  addRecent,
  EMPTY_LIBRARY_KEEP,
  itemsInView,
  keepKey,
  type LibraryKeep,
  type LibraryView,
  loadLibraryKeep,
  removeCollection,
  restoreCollection,
  setListed,
  updateLibraryKeep,
  viewList
} from '@/store/library-keep'
import { notify } from '@/store/notifications'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

import { useLibraryKeepCopy } from './library-keep-copy'
import type { ItemIndexView } from './use-item-index'

const UNDO_MS = 10_000

/** The dialog that names a collection: a new one (holding `item` when it came from an item's menu),
 *  or an existing one to rename. */
export interface CollectionDraft {
  id?: string
  item?: ArtifactRecord
}

export interface LibraryKeepView {
  keep: LibraryKeep
  /** The view shown; a collection deleted meanwhile falls back to everything. */
  view: LibraryView
  setView: (view: LibraryView) => void
  draft: CollectionDraft | null
  setDraft: (draft: CollectionDraft | null) => void
  /** Apply a change, and say so when it could not be saved. */
  apply: (change: (keep: LibraryKeep) => LibraryKeep) => boolean
  connectionOf: (item: ArtifactRecord) => string
  keyOf: (item: ArtifactRecord) => string
  hide: (item: ArtifactRecord) => void
  deleteCollection: (id: string) => void
  noteOpened: (item: ArtifactRecord) => void
}

/** The Library page's kept lists for the item menus in its cards and rows; null outside the page. */
export const LibraryKeepContext = createContext<LibraryKeepView | null>(null)

export const useLibraryKeepContext = () => useContext(LibraryKeepContext)

const chatOf = (profile: string | undefined, sessionId: string) => `${profile || 'default'}\u0000${sessionId}`

/** What the user keeps for the active connection, and the index narrowed to the view they picked.
 *  `fallbackFocus` takes the focus when a change removes the row or card that held it. */
export function useLibraryKeep(
  index: Pick<ItemIndexView, 'chats' | 'items'>,
  fallbackFocus: RefObject<HTMLElement | null>
) {
  const owner = ownerKeyOf(useStore($activeConnectionId))
  const keep = useStore($libraryKeep)[owner] ?? EMPTY_LIBRARY_KEEP
  const copy = useLibraryKeepCopy()
  const [picked, setView] = useState<LibraryView>('all')
  const [draft, setDraft] = useState<CollectionDraft | null>(null)
  const view = viewList(keep, picked) ? picked : 'all'

  useEffect(() => loadLibraryKeep(owner), [owner])

  const connections = useMemo(
    () => new Map(Object.values(index.chats).map(chat => [chatOf(chat.profile, chat.sessionId), chat.connectionId])),
    [index.chats]
  )

  // An item the index no longer follows carries its connection in its stored record.
  const storedConnections = useMemo(
    () => new Map(Object.values(keep.records).map(record => [record.item.id, record.connectionId])),
    [keep.records]
  )

  const connectionOf = useCallback(
    (item: ArtifactRecord) =>
      connections.get(chatOf(item.profile, item.sessionId)) ?? storedConnections.get(item.id) ?? owner,
    [connections, owner, storedConnections]
  )

  const keys = useMemo(
    () =>
      new Map(
        index.items.map(item => [
          item.id,
          keepKey(connections.get(chatOf(item.profile, item.sessionId)) ?? owner, item)
        ])
      ),
    [connections, index.items, owner]
  )

  const shown = useMemo(
    () => itemsInView(keep, view, { chats: index.chats, items: index.items, keys }),
    [index.chats, index.items, keep, keys, view]
  )

  const apply = useCallback(
    (change: (current: LibraryKeep) => LibraryKeep) => {
      const saved = updateLibraryKeep(owner, change)

      if (!saved) {
        notify({ kind: 'error', message: copy.saveFailed })
      }

      requestAnimationFrame(() => {
        if (document.activeElement === document.body) {
          fallbackFocus.current?.focus()
        }
      })

      return saved
    },
    [copy, fallbackFocus, owner]
  )

  const hide = useCallback(
    (item: ArtifactRecord) => {
      const connectionId = connectionOf(item)

      if (apply(setListed('hidden', connectionId, item, true))) {
        notify({
          action: { label: copy.undo, onClick: () => void apply(setListed('hidden', connectionId, item, false)) },
          durationMs: UNDO_MS,
          kind: 'info',
          message: copy.hiddenNotice(item.label)
        })
      }
    },
    [apply, connectionOf, copy]
  )

  const deleteCollection = useCallback(
    (id: string) => {
      const before = keep
      const name = before.collections.find(entry => entry.id === id)?.name ?? ''

      if (apply(removeCollection(id))) {
        notify({
          action: { label: copy.undo, onClick: () => void apply(restoreCollection(id, before)) },
          durationMs: UNDO_MS,
          kind: 'info',
          message: copy.deletedNotice(name)
        })
      }
    },
    [apply, copy, keep]
  )

  const context = useMemo<LibraryKeepView>(
    () => ({
      apply,
      connectionOf,
      deleteCollection,
      draft,
      hide,
      keep,
      keyOf: item => keys.get(item.id) ?? keepKey(connectionOf(item), item),
      // Opening is not a save the user asked for, so a full storage stays quiet here.
      noteOpened: item => void updateLibraryKeep(owner, addRecent(connectionOf(item), item)),
      setDraft,
      setView,
      view
    }),
    [apply, connectionOf, deleteCollection, draft, hide, keep, keys, owner, view]
  )

  return { ...shown, context }
}
