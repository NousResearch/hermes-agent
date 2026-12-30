import { useCallback, useLayoutEffect, useRef, useState } from 'react'

import { afterVirtualKeyboardCloses } from '@/lib/browser-viewport'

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
 *
 * On a phone with the keyboard up, opening waits for it to close: the menu takes
 * focus from the composer, and the docked composer (with the menu on it) then
 * drops by the keyboard's height, putting another row under the finger. A menu
 * whose own search field keeps the keyboard up passes `keepsKeyboard`.
 *
 * `shut` keeps the menu closed for a reason of its own, the same way.
 */
export function usePaneGatedMenu({
  keepsKeyboard = false,
  shut = false
}: { keepsKeyboard?: boolean; shut?: boolean } = {}) {
  const paneVisible = useComposerVisible()
  const [open, setOpenState] = useState(false)
  const usable = paneVisible && !shut
  const usableRef = useRef(usable)
  usableRef.current = usable

  const cancelPendingRef = useRef<(() => void) | null>(null)

  const cancelPending = useCallback(() => {
    cancelPendingRef.current?.()
    cancelPendingRef.current = null
  }, [])

  useLayoutEffect(() => {
    if (!usable) {
      cancelPending()
      setOpenState(false)
    }
  }, [cancelPending, usable])

  useLayoutEffect(() => cancelPending, [cancelPending])

  const setOpen = useCallback(
    (next: boolean | ((previous: boolean) => boolean)) => {
      cancelPending()

      const apply = () =>
        setOpenState(previous => usableRef.current && (typeof next === 'function' ? next(previous) : next))

      if (next === true && !keepsKeyboard) {
        cancelPendingRef.current = afterVirtualKeyboardCloses(apply)
      } else {
        apply()
      }
    },
    [cancelPending, keepsKeyboard]
  )

  return { open: open && usable, paneVisible, setOpen }
}
