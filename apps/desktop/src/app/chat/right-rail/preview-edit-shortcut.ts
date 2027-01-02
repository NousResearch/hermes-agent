import { type RefObject, useEffect, useRef } from 'react'

import { isElementInHiddenPane, useSplitVisible } from '@/components/pane-shell/pane-visibility'
import { $activeTreeGroup, $hoveredTreeGroup } from '@/components/pane-shell/tree/store'
import { isEditableTarget, isFocusWithin, overlayIsOpen } from '@/lib/keybinds/combo'

/** The read view of every mounted file preview, and how to edit it (null when it cannot be edited). */
const previews = new Map<HTMLElement, () => (() => void) | null>()

const zoneOf = (el: HTMLElement) => el.closest<HTMLElement>('[data-tree-group]')?.dataset.treeGroup

/** The zone of the preview last clicked or focused. An id, so it outlives that preview's elements. */
let lastUsedZone: string | undefined

/** The preview the user means: the one with focus, else the only one on screen, else the one in the
 *  hovered, active or last used zone. Background tabs stay mounted and never count. */
function targetPreview(): HTMLElement | undefined {
  const visible = [...previews.keys()].filter(el => !isElementInHiddenPane(el))
  const focusedPane = document.activeElement?.closest('[data-preview-pane]')

  // A focused pane that offers nothing to edit (a binary file, a web page) must not open another file.
  if (focusedPane || visible.length < 2) {
    return focusedPane ? visible.find(el => focusedPane.contains(el)) : visible[0]
  }

  const zones = [$hoveredTreeGroup.get(), $activeTreeGroup.get(), lastUsedZone]

  return zones.map(zone => visible.find(el => zone && zoneOf(el) === zone)).find(Boolean)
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
  // A full page (Artifacts) hides the chat's previews with their split; their tab stays the active one.
  const onScreen = useSplitVisible()

  // Every render: the read view mounts and unmounts with loading, errors and the editor.
  useEffect(() => {
    const view = viewRef.current

    if (!view || !onScreen) {
      return
    }

    const onUse = () => {
      lastUsedZone = zoneOf(view)
    }

    previews.set(view, () => latest.current)
    view.addEventListener('focusin', onUse)
    view.addEventListener('pointerdown', onUse)

    return () => {
      previews.delete(view)
      view.removeEventListener('focusin', onUse)
      view.removeEventListener('pointerdown', onUse)
    }
  })
}
