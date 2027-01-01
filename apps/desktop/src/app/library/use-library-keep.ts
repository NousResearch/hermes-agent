import { useStore } from '@nanostores/react'
import { createContext, type RefObject, useCallback, useContext, useEffect, useMemo, useState } from 'react'

import { $activeConnectionId } from '@/store/connections'
import { ownerKeyOf } from '@/store/library-items'
import {
  $libraryKeep,
  addRecent,
  currentKeepKey,
  EMPTY_LIBRARY_KEEP,
  itemsInView,
  keepKey,
  type LibraryKeep,
  type LibraryView,
  loadLibraryKeep,
  removeCollection,
  restoreCollection,
  setListed,
  setListedKey,
  updateLibraryKeep,
  viewList
} from '@/store/library-keep'
import { notify } from '@/store/notifications'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

import { useLibraryKeepCopy } from './library-keep-copy'
import type { LibraryItemsView } from './use-library-items'

const UNDO_MS = 10_000

/** The dialog that names a collection: a new one (holding `item` when it came from an item's menu),
 *  or an existing one to rename. */
export interface CollectionDraft {
  id?: string
  item?: ArtifactRecord
}

/** The collection just deleted, with the change that brings it back, until its Undo is used or dismissed. */
export interface DeletedCollection {
  id: string
  name: string
  restore: (keep: LibraryKeep) => LibraryKeep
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
  /** Takes the focus when a change removed the row or card whose menu held it. */
  focusFallback: () => void
  keyOf: (item: ArtifactRecord) => string
  hide: (item: ArtifactRecord) => void
  deleteCollection: (id: string) => void
  deleted: DeletedCollection | null
  dismissDeleted: () => void
  undoDelete: () => void
  noteOpened: (item: ArtifactRecord) => void
}

/** The Library page's kept lists for the item menus in its cards and rows; null outside the page. */
export const LibraryKeepContext = createContext<LibraryKeepView | null>(null)

export const useLibraryKeepContext = () => useContext(LibraryKeepContext)

/** What the user keeps for the active connection, and the index narrowed to the view they picked. */
export function useLibraryKeep(
  index: Pick<LibraryItemsView, 'chats' | 'items'>,
  fallbackFocus: RefObject<HTMLElement | null>
) {
  const owner = ownerKeyOf(useStore($activeConnectionId))
  const keep = useStore($libraryKeep)[owner] ?? EMPTY_LIBRARY_KEEP
  const copy = useLibraryKeepCopy()
  const [picked, setView] = useState<LibraryView>('all')
  const [draft, setDraft] = useState<CollectionDraft | null>(null)
  const [deleted, setDeleted] = useState<DeletedCollection | null>(null)
  const view = viewList(keep, picked) ? picked : 'all'

  useEffect(() => loadLibraryKeep(owner), [owner])

  // A chat's id repeats on another machine: ownership rides on the item itself, never on its id.
  const itemOwners = useMemo(() => {
    const owners = new WeakMap<ArtifactRecord, string>()

    for (const chat of Object.values(index.chats)) {
      for (const item of chat.items) {
        owners.set(item, chat.connectionId)
      }
    }

    return owners
  }, [index.chats])

  const recordOwners = useMemo(() => {
    const owners = new WeakMap<ArtifactRecord, string>()

    for (const record of Object.values(keep.records)) {
      owners.set(record.item, record.connectionId)
    }

    return owners
  }, [keep.records])

  // An item the index no longer follows carries its connection in its stored record.
  const storedConnections = useMemo(
    () => new Map(Object.values(keep.records).map(record => [record.item.id, record.connectionId])),
    [keep.records]
  )

  const connectionOf = useCallback(
    (item: ArtifactRecord) =>
      itemOwners.get(item) ?? recordOwners.get(item) ?? storedConnections.get(item.id) ?? owner,
    [itemOwners, owner, recordOwners, storedConnections]
  )

  const itemKeys = useMemo(() => {
    const keys = new WeakMap<ArtifactRecord, string>()

    for (const item of index.items) {
      keys.set(item, keepKey(connectionOf(item), item))
    }

    return keys
  }, [connectionOf, index.items])

  const keyOf = useCallback(
    (item: ArtifactRecord) => itemKeys.get(item) ?? keepKey(connectionOf(item), item),
    [connectionOf, itemKeys]
  )

  const shown = useMemo(
    () => itemsInView(keep, view, { chats: index.chats, items: index.items, keyOf }),
    [index.chats, index.items, keep, keyOf, view]
  )

  const apply = useCallback(
    (change: (current: LibraryKeep) => LibraryKeep) => {
      const saved = updateLibraryKeep(owner, change)

      if (!saved) {
        notify({ kind: 'error', message: copy.saveFailed })
      }

      return saved
    },
    [copy, owner]
  )

  const hide = useCallback(
    (item: ArtifactRecord) => {
      const connectionId = connectionOf(item)

      if (apply(setListed('hidden', connectionId, item, true))) {
        notify({
          action: {
            label: copy.undo,
            onClick: () => void apply(setListedKey('hidden', currentKeepKey(keepKey(connectionId, item)), false))
          },
          durationMs: UNDO_MS,
          // One slot: the notice on screen is always the latest hide, never one queued behind another.
          id: 'library-hidden',
          kind: 'info',
          message: copy.hiddenNotice(item.label)
        })
      }
    },
    [apply, connectionOf, copy]
  )

  const deleteCollection = useCallback(
    (id: string) => {
      if (apply(removeCollection(id))) {
        setDeleted({
          id,
          name: keep.collections.find(entry => entry.id === id)?.name ?? '',
          restore: restoreCollection(id, keep)
        })
      }
    },
    [apply, keep]
  )

  const undoDelete = useCallback(() => {
    if (deleted && apply(deleted.restore)) {
      setDeleted(null)
      setView(`collection:${deleted.id}`)
    }
  }, [apply, deleted])

  // Another machine's lists must never get this one's collection back.
  useEffect(() => setDeleted(null), [owner])

  const context = useMemo<LibraryKeepView>(
    () => ({
      apply,
      connectionOf,
      deleteCollection,
      deleted,
      dismissDeleted: () => setDeleted(null),
      draft,
      focusFallback: () => fallbackFocus.current?.focus(),
      hide,
      keep,
      keyOf,
      // Opening is not a save the user asked for, so a full storage stays quiet here.
      noteOpened: item => void updateLibraryKeep(owner, addRecent(connectionOf(item), item)),
      setDraft,
      setView: next => {
        setDeleted(null)
        setView(next)
      },
      undoDelete,
      view
    }),
    [apply, connectionOf, deleteCollection, deleted, draft, fallbackFocus, hide, keep, keyOf, owner, undoDelete, view]
  )

  return { ...shown, context }
}
