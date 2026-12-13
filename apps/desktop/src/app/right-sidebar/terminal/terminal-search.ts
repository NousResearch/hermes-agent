import { type ISearchOptions, SearchAddon } from '@xterm/addon-search'
import type { Terminal } from '@xterm/xterm'

// The find bar's terminal half. xterm paints its rows on a canvas, so the DOM
// walker in lib/find-in-page-scope.ts can never see terminal output. Every
// terminal registers its search addon here, and the find store drives the one
// that held focus when the bar opened.

interface SearchableTerminal {
  host: HTMLElement
  search: SearchAddon
  term: Terminal
}

const searchable = new Set<SearchableTerminal>()

/** Load the search addon into `term` and make it findable while focus is
 *  inside `host`. Returns the unregister fn; the addon itself is disposed
 *  with the terminal. */
export function attachTerminalSearch(term: Terminal, host: HTMLElement): () => void {
  const search = new SearchAddon()
  term.loadAddon(search)
  const entry = { host, search, term }
  searchable.add(entry)

  return () => {
    searchable.delete(entry)
  }
}

export interface TerminalFindResult {
  /** 1-based, 0 when no match is active (none found, or past the highlight cap). */
  activeOrdinal: number
  count: number
}

export type TerminalFindStep = 'first' | 'next' | 'previous'

export interface TerminalFind {
  run: (query: string, step: TerminalFindStep) => void
  /** Clear highlights and the match selection, and hand focus back to the terminal. */
  release: () => void
}

// Decoration colors must be #RRGGBB. Amber reads as "search hit" on both
// grounds; the active match is the stronger tone.
const DARK_DECORATIONS = {
  matchBackground: '#5b4a12',
  matchOverviewRuler: '#a07d1c',
  activeMatchBackground: '#a8761a',
  activeMatchColorOverviewRuler: '#e0a526'
}

const LIGHT_DECORATIONS = {
  matchBackground: '#fbe7a1',
  matchOverviewRuler: '#d9a521',
  activeMatchBackground: '#f5b942',
  activeMatchColorOverviewRuler: '#c98a0a'
}

const darkByColor = new Map<string, boolean>()

// The surface arrives as whatever the CSS token computes to (`color(srgb …)`,
// `rgb(…)`, hex), so let the canvas resolve it to sRGB bytes instead of parsing.
function isDarkColor(color: string | undefined): boolean {
  if (!color) {
    return true
  }

  let dark = darkByColor.get(color)

  if (dark === undefined) {
    const context = document.createElement('canvas').getContext('2d', { willReadFrequently: true })

    if (!context) {
      return true
    }

    context.fillStyle = color
    context.fillRect(0, 0, 1, 1)
    const [r, g, b] = context.getImageData(0, 0, 1, 1).data
    dark = 0.2126 * r + 0.7152 * g + 0.0722 * b < 128
    darkByColor.set(color, dark)
  }

  return dark
}

function searchOptions(term: Terminal): ISearchOptions {
  return { decorations: isDarkColor(term.options.theme?.background) ? DARK_DECORATIONS : LIGHT_DECORATIONS }
}

/**
 * Capture the terminal that holds focus (`active`) as the find target, or
 * null when focus is not inside a registered terminal. `onResults` receives
 * every result change, including the re-scan xterm runs when new output lands
 * while the bar is open.
 */
export function captureTerminalFind(
  onResults: (result: TerminalFindResult) => void,
  active: Element | null = document.activeElement
): null | TerminalFind {
  const entry = active ? [...searchable].find(candidate => candidate.host.contains(active)) : undefined

  if (!entry) {
    return null
  }

  const { search, term } = entry
  const live = () => searchable.has(entry)

  const subscription = search.onDidChangeResults(({ resultCount, resultIndex }) =>
    onResults({ activeOrdinal: resultIndex + 1, count: resultCount })
  )

  return {
    run(query, step) {
      if (!live()) {
        return
      }

      if (!query) {
        search.clearDecorations()
        term.clearSelection()
        onResults({ activeOrdinal: 0, count: 0 })

        return
      }

      const options = searchOptions(term)

      if (step === 'next') {
        search.findNext(query, options)
      } else {
        // Typing lands on the most recent match (the bottom of the scrollback,
        // where the output the user just saw is), and extends it in place.
        search.findPrevious(query, step === 'first' ? { ...options, incremental: true } : options)
      }
    },
    release() {
      subscription.dispose()

      if (!live()) {
        return
      }

      search.clearDecorations()
      term.clearSelection()

      // Only take focus back from the bar itself: a user who moved on to the
      // composer keeps it.
      const focused = document.activeElement

      if (!focused || focused === document.body || focused.closest('[data-slot="find-bar"]')) {
        term.focus()
      }
    }
  }
}
