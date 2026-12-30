/**
 * Windowed views (fixed-row virtualization: the file preview's SourceView and
 * line-numbered FileDiffPanel) mount only the rows near the viewport, so the
 * find walker cannot count or reach a match on row 2000 from the DOM while the
 * reader is at the top. Such a view registers its scroller here with its FULL
 * backing rows and a way to bring a row on screen. The walker then counts
 * matches on the backing text and, when stepping, reveals the target row
 * before highlighting the (now mounted) DOM — windowing stays intact.
 *
 * Mounted rows are tagged with `data-find-row` / `data-find-row-start`
 * (find-text-match.ts) so a DOM hit maps back to its backing row.
 */

export const FIND_VIRTUAL_ATTR = 'data-find-virtual'

export interface FindVirtualSource {
  /** Backing text of every row, mounted or not, exactly as each row renders. */
  rows: readonly string[]
  /** Scroll `row` into view and commit the window synchronously, so the row's
   *  DOM exists when this returns. */
  revealRow: (row: number) => void
  /** Row showing `line` of the file (or the last one before it, else -1), for views where rows are not lines:
   *  a diff also has removed ones. */
  rowOfLine?: (line: number) => number
}

export interface FoundVirtualSource {
  element: HTMLElement
  source: FindVirtualSource
}

const sources = new WeakMap<Element, FindVirtualSource>()
const changeListeners = new Set<() => void>()

function notifyChange(): void {
  for (const listener of [...changeListeners]) {
    listener()
  }
}

/** Register `element` (the view's scroller). Returns the unregister fn. A new
 *  registration (new backing rows after a reload or view switch) notifies
 *  `onFindVirtualSourceChange` listeners so an open search can refresh. */
export function registerFindVirtualSource(element: HTMLElement, source: FindVirtualSource): () => void {
  sources.set(element, source)
  element.setAttribute(FIND_VIRTUAL_ATTR, '')
  notifyChange()

  return () => {
    if (sources.get(element) === source) {
      sources.delete(element)
      element.removeAttribute(FIND_VIRTUAL_ATTR)
      notifyChange()
    }
  }
}

/** Listen for any (un)registration. Returns the unsubscribe fn. */
export function onFindVirtualSourceChange(listener: () => void): () => void {
  changeListeners.add(listener)

  return () => {
    changeListeners.delete(listener)
  }
}

/** The windowed view inside (or at) `root`, if one is registered. */
export function findVirtualSourceIn(root: Element): FoundVirtualSource | null {
  const selector = `[${FIND_VIRTUAL_ATTR}]`
  const element = root.matches(selector) ? (root as HTMLElement) : root.querySelector<HTMLElement>(selector)
  const source = element ? sources.get(element) : undefined

  return element && source ? { element, source } : null
}
