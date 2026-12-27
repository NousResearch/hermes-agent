import { type KeyboardEvent, useCallback, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

/**
 * Keeps Enter on the row a person sees on top while the rows follow the text in a later render.
 *
 * cmdk marks the top row when the text changes, which is before the new rows are there. They then
 * replace the marked row, nothing is marked, and Enter does nothing.
 */
export function useTopRow(search: string, page: string | null) {
  const commandRef = useRef<HTMLDivElement>(null)
  const [enteredFor, setEnteredFor] = useState<string | null>(null)

  /** For when the rows of another text or page are on screen. cmdk marks its first row on Home. */
  const markTopRow = useCallback(() => {
    commandRef.current?.dispatchEvent(
      new window.KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Home' })
    )
  }, [])

  return {
    /** For the `Command` element. Enter first puts the typed text's rows on screen, so that it never
     *  runs a row listed for the text before. */
    command: {
      onKeyDownCapture: (event: KeyboardEvent) => {
        if (event.key === 'Enter') {
          flushSync(() => setEnteredFor(search))
        }
      },
      ref: commandRef
    },
    /** For the row list. `rowsNow`: Enter came for this text, so its rows must not wait. */
    rows: { onRows: markTopRow, page, rowsNow: enteredFor === search, search }
  }
}
