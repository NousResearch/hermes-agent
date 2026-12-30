import { type RefObject, useEffect, useRef } from 'react'

import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'
import { $activeTreeGroup, $hoveredTreeGroup } from '@/components/pane-shell/tree/store'
import { isEditableTarget, isFocusWithin, overlayIsOpen } from '@/lib/keybinds/combo'

/** The read view of every mounted file preview, and how to edit it (null when it cannot be edited). */
const previews = new Map<HTMLElement, () => (() => void) | null>()

const zoneOf = (el: HTMLElement) => el.closest<HTMLElement>('[data-tree-group]')?.dataset.treeGroup

/** The preview the user means: the one with focus, else the only one on screen, else the one in the
 *  hovered or last used zone. Background tabs stay mounted and never count. */
function targetPreview(): HTMLElement | undefined {
  const visible = [...previews.keys()].filter(el => !isElementInHiddenPane(el))
  const focused = visible.find(el => el.contains(document.activeElement))

  if (focused || visible.length < 2) {
    return focused ?? visible[0]
  }

  const inZone = (zone: null | string) => (zone ? visible.find(el => zoneOf(el) === zone) : undefined)

  return inZone($hoveredTreeGroup.get()) ?? inZone($activeTreeGroup.get())
}

/** `view.editPreview`: open the editor on the visible preview. False when there is nothing to edit or
 *  the key belongs to a text field, a terminal or a dialog, so it stays theirs. */
export function editVisiblePreview(): boolean {
  if (isEditableTarget(document.activeElement) || isFocusWithin('[data-terminal]') || overlayIsOpen()) {
    return false
  }

  const preview = targetPreview()
  const edit = preview && previews.get(preview)?.()

  edit?.()

  return Boolean(edit)
}

/** Offer the read view at `viewRef` to `view.editPreview`. */
export function usePreviewEditShortcut(
  viewRef: RefObject<HTMLElement | null>,
  canEdit: boolean,
  onEdit: () => void
): void {
  const latest = useRef<(() => void) | null>(null)
  latest.current = canEdit ? onEdit : null

  // Every render: the read view mounts and unmounts with loading, errors and the editor.
  useEffect(() => {
    const view = viewRef.current

    if (!view) {
      return
    }

    previews.set(view, () => latest.current)

    return () => void previews.delete(view)
  })
}
