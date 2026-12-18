import { useCallback, useLayoutEffect, useRef, useState } from 'react'

import { useComposerVisible } from './visibility'

/**
 * A composer menu's open state, tied to the visibility of its keep-alive pane
 * and floating-composer surface.
 *
 * Inactive tabs stay MOUNTED (`visibility: hidden` keeps their layout box), and
 * a popped-out floating composer switches owners by setting `display: none` and
 * `ComposerVisibleContext = false` while both split panes stay visible. A menu
 * left open on a hidden surface keeps its body-level portal alive; once its
 * trigger loses layout (`content-visibility: hidden` or `display: none`),
 * Floating UI anchors to a zero rect in the viewport's top-left corner.
 *
 * Closing in the same commit that hides the surface, reporting `open` as false
 * while hidden, and refusing `setOpen(true)` while hidden prevent both orphaned
 * portals and spontaneous re-opens when returning to the tab.
 */
export function usePaneGatedMenu() {
  const paneVisible = useComposerVisible()
  const [open, setOpenState] = useState(false)
  const visibleRef = useRef(paneVisible)
  visibleRef.current = paneVisible

  useLayoutEffect(() => {
    if (!paneVisible) {
      setOpenState(false)
    }
  }, [paneVisible])

  const setOpen = useCallback((next: boolean | ((previous: boolean) => boolean)) => {
    setOpenState(previous => {
      if (!visibleRef.current) {
        return false
      }

      return typeof next === 'function' ? next(previous) : next
    })
  }, [])

  return { open: open && paneVisible, paneVisible, setOpen }
}
