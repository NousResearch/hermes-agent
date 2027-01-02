import { useCallback, useRef, useState } from 'react'

import { releaseTypingFocus } from '@/components/ui/keyboard-first'
import { closeCommandPaletteForAction } from '@/store/command-palette'

// How long an action's own surface (find bar, model menu) has to mount and take the keyboard before
// it goes back to the composer. Typing in between still reaches the composer by type-to-focus.
const ACTION_FOCUS_MS = 150

/** Close the palette first and run the picked action once it has let go of focus. The action finds
 *  focus where the palette found it ("Close tab" closes the terminal you were in) and decides where
 *  it goes; with nothing claiming it, typing returns to the composer. */
export function useRunOnClosed() {
  const [opener] = useState(() => document.activeElement)
  const pending = useRef<(() => void) | undefined>(undefined)

  const runOnClosed = useCallback((run: (() => void) | undefined) => {
    pending.current = run
    closeCommandPaletteForAction()
  }, [])

  const onCloseAutoFocus = useCallback(
    (event: Event) => {
      if (pending.current) {
        event.preventDefault()

        if (opener instanceof HTMLElement) {
          opener.focus({ preventScroll: true })
        }

        const before = document.activeElement
        pending.current()
        setTimeout(() => {
          if (document.activeElement === before || document.activeElement === document.body) {
            releaseTypingFocus()
          }
        }, ACTION_FOCUS_MS)
      }
    },
    [opener]
  )

  return { onCloseAutoFocus, runOnClosed }
}
