import { type KeyboardEvent, type PointerEvent, useCallback, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

/** The keys with which cmdk marks another row. */
const MOVES = new Set(['ArrowDown', 'ArrowUp', 'End', 'Home'])
const CTRL_MOVES = new Set(['j', 'k', 'n', 'p'])

/**
 * Keeps Enter on the row a person sees on top while the rows follow the text in a later render.
 *
 * cmdk marks the top row when the text changes, which is before the new rows are there. They then
 * replace the marked row, nothing is marked, and Enter does nothing.
 */
export function useTopRow(search: string, page: string | null) {
  const commandRef = useRef<HTMLDivElement>(null)
  const [enteredFor, setEnteredFor] = useState<string | null>(null)
  const last = useRef<{ page: string | null; search: string } | null>(null)
  const marking = useRef(false)
  const moved = useRef(false)
  const picked = useRef<string | null>(null)
  const unasked = useRef<string | null>(null)

  /** For when other rows are on screen, or another row came to the top. A row the person picked
   *  stays marked when late rows arrive. cmdk marks its first row on Home. */
  const markTopRow = useCallback((rowsPage: string | null, rowsSearch: string) => {
    const valueOf = (row: string) => commandRef.current?.querySelector(row)?.getAttribute('data-value') ?? null
    const before = last.current
    const samePage = before?.page === rowsPage
    const typed = samePage && before?.search !== rowsSearch
    last.current = { page: rowsPage, search: rowsSearch }
    moved.current = false

    if (samePage && !typed && picked.current && picked.current === valueOf('[cmdk-item][aria-selected="true"]')) {
      return
    }

    picked.current = null
    unasked.current = before && !typed ? valueOf('[cmdk-item]:not([aria-disabled="true"])') : null
    marking.current = true
    commandRef.current?.dispatchEvent(
      new window.KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Home' })
    )
    marking.current = false
  }, [])

  /** Notes a highlight. True if it only came from opening a page or from late rows: that must not preview. */
  const isUnasked = useCallback((value: string) => {
    const is = unasked.current === value
    unasked.current = null

    if (moved.current) {
      moved.current = false
      picked.current = value
    }

    return is
  }, [])

  return {
    /** For the `Command` element. Enter first puts the typed text's rows on screen, so that it never
     *  runs a row listed for the text before. */
    command: {
      onKeyDownCapture: (event: KeyboardEvent) => {
        if (event.key === 'Enter' && event.repeat) {
          // A held Enter must not choose a row that came after the key went down.
          event.preventDefault()
        } else if (event.key === 'Enter') {
          flushSync(() => setEnteredFor(search))
        } else if (!marking.current && (MOVES.has(event.key) || (event.ctrlKey && CTRL_MOVES.has(event.key)))) {
          moved.current = true
        }
      },
      onPointerMoveCapture: (event: PointerEvent) => {
        const row = event.target instanceof Element ? event.target.closest('[cmdk-item]') : null
        moved.current ||= row?.getAttribute('aria-selected') === 'false'
      },
      ref: commandRef
    },
    isUnasked,
    /** For the row list. `rowsNow`: Enter came for this text, so its rows must not wait. */
    rows: { onRows: markTopRow, page, rowsNow: enteredFor === search, search }
  }
}
