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
  const last = useRef<{ page: string | null; search: string; top: string | null } | null>(null)
  const unasked = useRef<string | null>(null)

  /** For when other rows are on screen, or another row came to the top. A row the person picked
   *  stays marked when late rows arrive. cmdk marks its first row on Home. */
  const markTopRow = useCallback((rowsPage: string | null, rowsSearch: string) => {
    const valueOf = (row: string) => commandRef.current?.querySelector(row)?.getAttribute('data-value') ?? null
    const before = last.current
    const samePage = before?.page === rowsPage
    const marked = valueOf('[cmdk-item][aria-selected="true"]')

    if (before && samePage && before.search === rowsSearch && marked && marked !== before.top) {
      return
    }

    const top = valueOf('[cmdk-item]:not([aria-disabled="true"])')
    unasked.current = before && !(samePage && before.search !== rowsSearch) ? top : null
    last.current = { page: rowsPage, search: rowsSearch, top }
    commandRef.current?.dispatchEvent(
      new window.KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Home' })
    )
  }, [])

  /** Whether this highlight only came from opening a page or from late rows. It must not preview. */
  const isUnasked = useCallback((value: string) => {
    const is = unasked.current === value
    unasked.current = null

    return is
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
    isUnasked,
    /** For the row list. `rowsNow`: Enter came for this text, so its rows must not wait. */
    rows: { onRows: markTopRow, page, rowsNow: enteredFor === search, search }
  }
}
