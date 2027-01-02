/** The board on screen and its client-side card filter: text over title, description and id, plus tenant and
 *  assignee. */

import { useQuery, useQueryClient, useValue } from '@hermes/plugin-sdk'
import { useEffect, useMemo } from 'react'

import { $boardSlug, boardKey, fetchBoard, pendingEdits, useKanbanScope } from './api'
import type { KanbanBoard, KanbanTask } from './types'

/**
 * The board the page shows. A compact board carries previews of the descriptions, so while text is being
 * filtered every read asks for the whole board instead. Cards and descriptions are then one answer, whichever
 * way it changed; descriptions kept beside the board went stale when the two were read at different times.
 */
export function useBoard(archived: boolean, search: string) {
  const scope = useKanbanScope()
  const slug = useValue($boardSlug)
  const qc = useQueryClient()
  const whole = Boolean(search.trim())

  // Live updates ride the events socket (bindApi); this interval is only the
  // slow heartbeat for socketless paths (OAuth remotes, dropped connections).
  const query = useQuery({
    queryFn: () => fetchBoard(archived, slug, whole),
    queryKey: boardKey(scope, slug, archived),
    refetchInterval: 60_000
  })

  const upgrade = whole && query.data?.cards === 'compact'

  // Replaces a compact read already in flight. After `useQuery`, so this read runs the new `queryFn`. While
  // an edit is being saved, its own re-read asks for the whole board.
  useEffect(() => {
    const view = boardKey(scope, slug, archived)

    if (upgrade && pendingEdits(view) === 0) {
      void qc.invalidateQueries({ queryKey: view })
    }
  }, [archived, qc, scope, slug, upgrade])

  return query
}

interface CardFilter {
  assignee: string
  search: string
  tenant: string
}

/** The board with only the matching cards. Null while there is nothing to show yet: no board, or no match in
 *  a compact one, whose descriptions are only previews. */
export function useCardFilter(
  board: KanbanBoard | undefined,
  { assignee, search, tenant }: CardFilter
): KanbanBoard | null {
  const q = search.trim().toLowerCase()

  return useMemo(() => {
    if (!board) {
      return null
    }

    // Unfiltered, hand the board straight back: a poll must not rebuild every column for nothing.
    if (!q && !tenant && !assignee) {
      return board
    }

    const keep = (task: KanbanTask) =>
      (!q || `${task.title} ${task.body ?? ''} ${task.id}`.toLowerCase().includes(q)) &&
      (!tenant || task.tenant === tenant) &&
      (!assignee || task.assignee === assignee)

    const columns = board.columns.map(col => ({ ...col, tasks: col.tasks.filter(keep) }))

    return q && board.cards === 'compact' && columns.every(col => col.tasks.length === 0) ? null : { ...board, columns }
  }, [board, q, tenant, assignee])
}
