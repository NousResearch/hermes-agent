import { useStore } from '@nanostores/react'
import { type RefObject, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { useI18n } from '@/i18n'
import {
  $bulkSessionActions,
  $selectedSessionIds,
  $selectionModeActive,
  clearSessionSelection
} from '@/store/session-selection'

// Sidebar space whose clicks never cancel the selection: rows carry their own
// selection gestures, and the bar, menus and dialogs must not cancel the very
// action being clicked.
const KEEPS_SELECTION =
  '[data-session-selected], [data-row-actions], [data-session-selection-bar], [role="menu"], [role="dialog"], [data-slot="dropdown-menu-trigger"]'

// While selection mode is on, Escape and a click on other sidebar space (the
// empty area below the list, a section header, the nav) exit it. Escape yields
// to anything that already handled it or holds the focus (an open menu or
// dialog), so one press closes one thing.
function useSelectionDismiss(active: boolean, barRef: RefObject<HTMLDivElement | null>): void {
  useEffect(() => {
    if (!active) {
      return
    }

    const sidebar = barRef.current?.parentElement

    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null

      if (event.key === 'Escape' && !event.defaultPrevented && !target?.closest('[role="menu"], [role="dialog"]')) {
        clearSessionSelection()
      }
    }

    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as HTMLElement | null

      if (target && sidebar?.contains(target) && !target.closest(KEEPS_SELECTION)) {
        clearSessionSelection()
      }
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('pointerdown', onPointerDown, true)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('pointerdown', onPointerDown, true)
    }
  }, [active, barRef])
}

// The sidebar's compact bar for the explicit multi-select mode (entered via a
// row's "Select chats" menu item). Always mounted at a fixed spot in the
// sidebar; it paints nothing until selection mode is active, which keeps the
// mount point stable rather than conditional in the parent.
export function SidebarSelectionActionBar() {
  const { t } = useI18n()
  const s = t.sidebar.selection
  const active = useStore($selectionModeActive)
  const selectedIds = useStore($selectedSessionIds)
  const bulkActions = useStore($bulkSessionActions)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const barRef = useRef<HTMLDivElement>(null)

  useSelectionDismiss(active, barRef)

  if (!active) {
    return null
  }

  const count = selectedIds.length
  const disabled = !bulkActions || count === 0

  return (
    <div className="flex shrink-0 items-center gap-2 px-2 py-1.5" data-session-selection-bar="" ref={barRef}>
      <span className="min-w-0 flex-1 truncate text-xs text-(--ui-text-secondary)">{s.count(count)}</span>
      <Button
        disabled={disabled}
        onClick={() => void bulkActions?.archive(selectedIds)}
        size="xs"
        type="button"
        variant="secondary"
      >
        {s.archive}
      </Button>
      <Button disabled={disabled} onClick={() => setDeleteOpen(true)} size="xs" type="button" variant="destructive">
        {s.delete}
      </Button>
      <Button onClick={clearSessionSelection} size="xs" type="button" variant="text">
        {s.cancel}
      </Button>
      <ConfirmDialog
        confirmLabel={s.delete}
        description={s.deleteDesc(count)}
        destructive
        onClose={() => setDeleteOpen(false)}
        onConfirm={() => void bulkActions?.remove(selectedIds)}
        open={deleteOpen}
        title={s.deleteTitle(count)}
      />
    </div>
  )
}
