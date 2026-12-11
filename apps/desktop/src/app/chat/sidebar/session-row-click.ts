// Executes the gesture a left-click on a sidebar session row resolves to
// (session-row-gesture.ts resolves, this applies). Lives outside the row
// component so the row stays within its size/complexity budget; the gesture
// table itself is documented on `resolveSessionRowClick`.

import type { MouseEvent } from 'react'

import { openSession } from '@/app/open-session'
import type { SessionInfo } from '@/hermes'
import { triggerHaptic } from '@/lib/haptics'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'

import { $sidebarRowSelection, extendRange, selectRow, toggleRow, visibleSidebarRowKeys } from './selection'
import { resolveSessionRowClick } from './session-row-gesture'

export function applySessionRowClick(
  event: MouseEvent<HTMLElement>,
  row: { onArchive: () => void; onResume: () => void; rowKey: string; session: SessionInfo }
): void {
  const { onArchive, onResume, rowKey, session } = row

  // Modifier-click gestures on a row:
  //   ⇧          → extend the selection range from the anchor
  //   ⌘/⌃        → toggle this row in/out of the selection
  //   ⌘/⌃ + ⇧    → pop into its own window (needs standalone windows)
  //   ⌥ + ⇧      → archive
  // A plain click resumes AND collapses any multi-selection to just this row
  // (the new anchor). ⇧ and ⌘/⌃ previously pinned / opened a tab; pin lives in
  // the row's ⋯ menu, right-click menu and drag, and middle-click still opens
  // a tab. Archive also lives in the row's ⋯ and right-click menus and as a
  // rebindable hotkey (`session.archive`). `openSession`'s 'window' intent
  // already falls back to 'tab' when the bridge lacks standalone windows, so
  // the resolver can always offer the window action here.
  const action = resolveSessionRowClick(event, { canOpenWindow: true })

  if (action === 'resume') {
    if (canOpenSessionOwner(session.id, sessionOwnerRouteFromRow(session))) {
      $sidebarRowSelection.set(selectRow(rowKey))
      onResume()
    }

    return
  }

  event.preventDefault()
  event.stopPropagation()
  triggerHaptic('selection')

  if (action === 'archive') {
    onArchive()
  } else if (action === 'pin') {
    // The range is computed over the rows actually rendered, in display
    // order, within this row's sidebar scope.
    $sidebarRowSelection.set(
      extendRange($sidebarRowSelection.get(), visibleSidebarRowKeys(event.currentTarget), rowKey)
    )
  } else if (action === 'newTab') {
    $sidebarRowSelection.set(toggleRow($sidebarRowSelection.get(), rowKey))
  } else {
    openSession(session.id, () => undefined, 'window', {
      workspaceMode: 'sessions',
      ownerRoute: sessionOwnerRouteFromRow(session)
    })
  }
}
