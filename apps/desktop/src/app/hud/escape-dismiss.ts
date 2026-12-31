import { useEffect } from 'react'

import { closeHud } from '@/store/hud'

/**
 * Escape lets go of the HUD without aiming at it. Closing from the pointer
 * means winning a race with click-through — the window has to be solid under
 * the cursor at the instant of the click, and a HUD that is sitting idle
 * click-through (or was just opened under a stationary pointer) can eat the
 * first press or two. The keyboard has no such race.
 *
 * Dismissal is the FALLBACK for an unclaimed Escape, never the first claim:
 * the listener sits on window in the bubble phase, so the focused surface
 * (the composer's own Escape handling for queued edits, quotes and stopping
 * turns), the composer's window-level cancel handler, and any open escape
 * layer all run first. Whoever consumes the key preventDefaults it, and the
 * `defaultPrevented` check below is what stands this down. A capture-phase
 * listener here would run before all of them and steal the key.
 */
export function useHudEscapeDismiss(): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) {
        return
      }

      // An open popover, menu or dialog owns Escape first: it closes itself,
      // and dismissing here too would take the whole HUD down with it. The
      // escape layer normally consumes the event before it bubbles this far;
      // this guard covers layers that close without preventDefaulting.
      if (document.querySelector('[data-radix-popper-content-wrapper], [role="dialog"], [role="menu"]') !== null) {
        return
      }

      event.preventDefault()
      closeHud()
    }

    window.addEventListener('keydown', onKeyDown)

    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])
}
