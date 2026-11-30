import { useEffect, useId, useMemo } from 'react'

import { hideCollapsedGroupRows, type SidebarListRow } from '@/lib/session-date-groups'
import { forgetSessionRowOrder, registerSessionRowOrder } from '@/store/session-selection'

/** The section's shown rows: closed date/status buckets keep their divider and
 *  drop the sessions under it, and the result is the same array when nothing
 *  is collapsed, so the virtualizer's rows ref stays stable across parent
 *  re-renders. Also published as the order ⇧-click ranges walk in selection
 *  mode. The DATA order, not the
 *  mounted one: virtualization renders a window, and a range from a row
 *  scrolled out of view must still cover everything between its two ends.
 *  Each section instance is its own list, so a range never crosses sections.
 *  A grouped section (profile/project lanes) publishes nothing: one order
 *  across lanes would let a range spill from one lane into the next, so
 *  ⇧-click there selects just the clicked row. */
export function useSelectableRows(
  flatRows: SidebarListRow[],
  isGroupOpen: (key: string) => boolean,
  grouped: boolean
): SidebarListRow[] {
  const visibleRows = useMemo(() => hideCollapsedGroupRows(flatRows, isGroupOpen), [flatRows, isGroupOpen])
  const listKey = useId()

  useEffect(() => {
    if (grouped) {
      return
    }

    registerSessionRowOrder(
      listKey,
      visibleRows.flatMap(row => (row.kind === 'session' ? [row.entry.session.id] : []))
    )

    return () => forgetSessionRowOrder(listKey)
  }, [grouped, listKey, visibleRows])

  return visibleRows
}
