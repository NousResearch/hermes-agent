import { useLayoutEffect, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'

/**
 * A composer menu's open state, tied to the visibility of its keep-alive pane.
 *
 * Inactive tabs stay MOUNTED (`visibility: hidden` keeps their layout box), so a
 * menu left open on the tab you just left keeps its body-level portal open over
 * the new one. Worse, a trigger that loses layout (a route-covered layer using
 * `content-visibility: hidden`, a display:none zone) has a zero rect, and
 * Floating UI then parks the menu in the viewport's top-left corner.
 *
 * Closing in the same commit that hides the pane — and reporting `open` as
 * false while hidden — means the portal cannot outlive its anchor, and the
 * controlled Root ignores a click that lands on a hidden trigger.
 */
export function usePaneGatedMenu() {
  const paneVisible = usePaneVisible()
  const [open, setOpen] = useState(false)

  useLayoutEffect(() => {
    if (!paneVisible) {
      setOpen(false)
    }
  }, [paneVisible])

  return { open: open && paneVisible, paneVisible, setOpen }
}
