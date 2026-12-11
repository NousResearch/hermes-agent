// Shared multi-selection (⇧/⌘ click) wiring for the two sidebar shells: the
// classic ChatSidebar and the redesigned PortalSidebar. Both shells answer the
// same three jobs, and only the row-key→row lookup differs between them:
//
//   1. watch the shared selection atom (selection.ts) for the selected count;
//   2. Escape clears the selection — unless a text field (inline rename,
//      search) has focus, which owns that keypress;
//   3. expose the bulk verbs: each selected row's own per-session callback,
//      dispatched in selection order. The verbs are fire-and-forget (they
//      report their own failures), so the selection clears up front. The bulk
//      bar and every row's menu consume the actions through React context, so
//      a right-click during a multi-selection acts on the WHOLE selection
//      (session-actions-menu.tsx).

import { useStore } from '@nanostores/react'
import { type ReactNode, useCallback, useContext, useEffect, useMemo } from 'react'

import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'

import { $sidebarRowSelection, EMPTY_ROW_SELECTION, sidebarRowKey } from './selection'
import { type RowSelectionBatchActions, RowSelectionBatchActionsContext } from './session-actions-menu'

/** A resolved selection member: the id the per-session verb addresses plus the
 *  row behind it, when the shell's lists still hold it (a classic-shell row can
 *  sit in a slice the sidebar did not map, so `session` is best-effort). */
export interface SelectionRow {
  id: string
  session?: SessionInfo
}

export interface RowSelectionBatchResult {
  /** The bulk verbs, ready to hand to `RowSelectionBatchActionsContext.Provider`. */
  actions: RowSelectionBatchActions
  /** Rows currently selected (drives the count badge and the bulk bar). */
  count: number
}

/** See the module header. `rowsFor` resolves selection keys to rows in the
 *  shell's own lists; `archiveRow` / `deleteRow` invoke the SAME per-session
 *  callbacks the row's ⋯ menu uses, so batch and single differ only in
 *  iteration. */
export function useRowSelectionBatchActions({
  archiveRow,
  deleteRow,
  rowsFor
}: {
  archiveRow: (row: SelectionRow) => void
  deleteRow: (row: SelectionRow) => void
  rowsFor: (keys: ReadonlySet<string>) => SelectionRow[]
}): RowSelectionBatchResult {
  const count = useStore($sidebarRowSelection).selected.size

  useEffect(() => {
    if (count === 0) {
      return
    }

    const onKeyDown = (event: WindowEventMap['keydown']) => {
      if (event.key !== 'Escape') {
        return
      }

      const target = event.target as HTMLElement | null

      if (target && (target.isContentEditable || /^(input|textarea|select)$/i.test(target.tagName))) {
        return
      }

      $sidebarRowSelection.set(EMPTY_ROW_SELECTION)
    }

    document.addEventListener('keydown', onKeyDown)

    return () => document.removeEventListener('keydown', onKeyDown)
  }, [count])

  const actions = useMemo<RowSelectionBatchActions>(() => {
    const dispatch = (keys: ReadonlySet<string>, verb: (row: SelectionRow) => void) => {
      const rows = rowsFor(keys)

      $sidebarRowSelection.set(EMPTY_ROW_SELECTION)

      for (const row of rows) {
        verb(row)
      }
    }

    return {
      archiveRows: keys => dispatch(keys, archiveRow),
      deleteRows: keys => dispatch(keys, deleteRow)
    }
  }, [archiveRow, deleteRow, rowsFor])

  return { actions, count }
}

/** The minimal bulk affordance for a live multi-selection: count + Archive +
 *  Clear. The classic shell renders it in the sessions header's meta slot,
 *  the redesign shell as its own strip above the list. Self-guards: nothing
 *  renders until a 2+ row selection exists. The archive verb comes from the
 *  surrounding `RowSelectionBatchActionsContext.Provider`. */
export function RowSelectionBatchBar({ className }: { className?: string }) {
  const { t } = useI18n()
  const batchActions = useContext(RowSelectionBatchActionsContext)
  const count = useStoreSelector($sidebarRowSelection, selection => selection.selected.size)

  if (count < 2) {
    return null
  }

  return (
    <span className={cn('flex items-center gap-2', className)}>
      <span className="tabular-nums">{t.sidebar.selectedCount(count)}</span>
      <button
        className="text-(--ui-text-tertiary) hover:text-foreground"
        onClick={() => batchActions?.archiveRows($sidebarRowSelection.get().selected)}
        type="button"
      >
        {t.sidebar.row.archive}
      </button>
      <button
        className="text-(--ui-text-tertiary) hover:text-foreground"
        onClick={() => $sidebarRowSelection.set(EMPTY_ROW_SELECTION)}
        type="button"
      >
        {t.sidebar.row.clearSelection}
      </button>
    </span>
  )
}

/** Classic-shell resolver for the selection keys: the mapped row when the
 *  sidebar lists hold it, otherwise a bare id rebuilt from the `(profile, id)`
 *  row key so the per-session verb can still address the session. */
function resolveRowsFromKeyMap(keys: ReadonlySet<string>, sessionByRowKey: Map<string, SessionInfo>): SelectionRow[] {
  return [...keys].map(key => {
    const session = sessionByRowKey.get(key)

    return { id: session?.id ?? key.slice(key.indexOf('::') + 2), session }
  })
}

/** The classic ChatSidebar's complete batch wiring, so the component itself
 *  only spends one call: it maps the visible + archived sessions to row keys
 *  and binds the bulk verbs to the SAME per-session archive/delete callbacks
 *  the row menus use. */
export function useSessionRowBatchActions({
  archivedSessions,
  onDeleteSession,
  onArchiveSession,
  sessions
}: {
  archivedSessions: SessionInfo[]
  onDeleteSession: (sessionId: string, session?: SessionInfo) => void
  onArchiveSession: (sessionId: string, session?: SessionInfo) => void
  sessions: SessionInfo[]
}): RowSelectionBatchActions {
  const sessionByRowKey = useMemo(() => {
    const map = new Map<string, SessionInfo>()

    for (const session of [...sessions, ...archivedSessions]) {
      map.set(sidebarRowKey(session), session)
    }

    return map
  }, [archivedSessions, sessions])

  const rowsFor = useCallback((keys: ReadonlySet<string>) => resolveRowsFromKeyMap(keys, sessionByRowKey), [
    sessionByRowKey
  ])
  const archiveRow = useCallback((row: SelectionRow) => onArchiveSession(row.id, row.session), [onArchiveSession])
  const deleteRow = useCallback((row: SelectionRow) => onDeleteSession(row.id, row.session), [onDeleteSession])
  const { actions } = useRowSelectionBatchActions({ archiveRow, deleteRow, rowsFor })

  return actions
}

/** Sessions-header meta slot: the bulk bar while a multi-selection is live,
 *  the shell's own meta (grouping controls) otherwise. */
export function SidebarSelectionMeta({ fallback }: { fallback?: ReactNode }) {
  const count = useStoreSelector($sidebarRowSelection, selection => selection.selected.size)

  return count > 1 ? <RowSelectionBatchBar /> : fallback
}
