import { useCallback, useRef } from 'react'

import { releaseTypingFocus } from '@/components/ui/keyboard-first'
import { closeCommandPaletteForAction } from '@/store/command-palette'

// How long an action's own surface (find bar, model menu) has to mount and take the keyboard before
// it goes back to the composer. Typing in between still reaches the composer by type-to-focus.
const ACTION_FOCUS_MS = 150

/** Close the palette first and run the picked action once it has let go of focus. The action decides
 *  where focus goes; with none taken, typing returns to the composer. */
export function useRunOnClosed() {
  const pending = useRef<(() => void) | undefined>(undefined)

  const runOnClosed = useCallback((run: (() => void) | undefined) => {
    pending.current = run
    closeCommandPaletteForAction()
  }, [])

  const onCloseAutoFocus = useCallback((event: Event) => {
    if (pending.current) {
      event.preventDefault()
      pending.current()
      setTimeout(releaseTypingFocus, ACTION_FOCUS_MS)
    }
  }, [])

  return { onCloseAutoFocus, runOnClosed }
}
