import { useEffect, useState } from 'react'

import type { CatalogEntry } from './catalog-data'

/** How long a detail page outlives an installed list that came back empty, in case the next answer has it. */
const EMPTY_LIST_GRACE_MS = 1500

interface CatalogRows {
  available: CatalogEntry[]
  /** The first listed row, shown when nothing is selected. */
  first: CatalogEntry
  visibleById: ReadonlyMap<string, CatalogEntry>
}

interface InstallState {
  isInstalled: (entry: CatalogEntry) => boolean
  matchInstalled?: (entry: CatalogEntry) => CatalogEntry | undefined
  /** The installed list is not known: loading, or failed to load. */
  pending: (boolean | undefined)[]
}

interface Selection {
  id: string | null
  /** The detail is a dialog, not a pane beside the list. */
  inDialog: boolean
  open: boolean
  select: (id: string) => void
  setOpen: (open: boolean) => void
}

/** A deep link asks to open one entry; selection stays local afterwards. */
export function useLinkedEntry(
  linkedId: string | null | undefined,
  select: Selection['select'],
  setOpen: Selection['setOpen']
) {
  useEffect(() => {
    if (!linkedId) {
      return
    }

    select(linkedId)
    setOpen(true)
  }, [linkedId, select, setOpen])
}

const rowOf = (rows: CatalogEntry[], id: string | null | undefined) =>
  id ? rows.find(entry => entry.id === id) : undefined

/** The profile's own row, as opposed to a library row that merely reads as installed. */
const isOwned = (entry: CatalogEntry, { isInstalled }: InstallState) =>
  entry.id.startsWith('installed:') || Boolean(entry.provider && isInstalled(entry))

/** The row a missing entry lives on in, or how it went: `gone`, or `emptied` when the whole list went with it. */
function traceMissing(entry: CatalogEntry, available: CatalogEntry[], install: InstallState) {
  const owned = isOwned(entry, install)

  // An installed row may change its id, once its hub record arrives for one; its folder stays. The library is
  // asked only about a row that was not installed: a name alone could lead to another skill.
  const successor = owned
    ? entry.folder && available.find(row => row.folder === entry.folder)
    : rowOf(available, install.matchInstalled?.(entry)?.id)

  if (successor) {
    return { successor }
  }

  if (!owned || install.pending.some(Boolean)) {
    return {}
  }

  return available.some(row => isOwned(row, install)) ? { gone: true } : { emptied: true }
}

/** The entry the detail shows. While its dialog is open the entry is followed, never swapped for the first
 *  row: an install gives it the installed row's id, a refetch or a filter can drop its row for a moment, and
 *  the dialog closes only when an installed entry has left a loaded list. */
export function useSelectedEntry(
  { id, inDialog, open, select, setOpen }: Selection,
  { available, first, visibleById }: CatalogRows,
  install: InstallState
): CatalogEntry {
  const [shown, setShown] = useState<CatalogEntry | null>(null)
  const openId = inDialog && open ? id : null
  const listed = (id ? visibleById.get(id) : undefined) ?? rowOf(available, openId)
  const missing = !listed && openId && shown?.id === openId ? shown : null
  const next = openId ? (listed ?? missing) : null

  if (next !== shown) {
    setShown(next)
  }

  const { emptied, gone, successor } = missing ? traceMissing(missing, available, install) : {}

  if (successor) {
    select(successor.id)
  } else if (gone) {
    setOpen(false)
  }

  useEffect(() => {
    if (!emptied) {
      return
    }

    const timer = setTimeout(() => setOpen(false), EMPTY_LIST_GRACE_MS)

    return () => clearTimeout(timer)
  }, [emptied, setOpen])

  return listed ?? successor ?? missing ?? first
}
