// Term highlighting for the message the sidebar search jumped to.
//
// The sidebar row shows which message matched, but the arrived message is where
// the user reads: mark the matched words inside it so the jump lands on the
// reason for the jump. The transcript is React-owned, so the marks are inserted
// as plain DOM and unwrapped on a timer / on the next jump; a render that
// re-allocates the message simply takes our marks with it, and the unwrap only
// touches marks that are still connected.
const HIT_CLASS = 'search-hit-term'
const STYLE_ID = 'hermes-search-hit-style'
const SKIP_TAGS = new Set(['MARK', 'NOSCRIPT', 'SCRIPT', 'STYLE', 'TEXTAREA'])

export interface TermRange {
  end: number
  start: number
}

let timer: number | null = null

function ensureStyle(): void {
  if (document.getElementById(STYLE_ID)) {
    return
  }

  const style = document.createElement('style')

  style.id = STYLE_ID
  style.textContent = [
    `mark.${HIT_CLASS}{`,
    'background:var(--ui-selection-background,#ffd24a);',
    'color:var(--ui-text-primary,inherit);',
    'border-radius:3px;padding:0 1px;'
  ].join('')
  document.head.appendChild(style)
}

/** Unwrap every mark this module added, restoring the original text nodes. */
export function clearTermHighlights(): void {
  if (timer !== null) {
    window.clearTimeout(timer)
    timer = null
  }

  for (const mark of document.querySelectorAll<HTMLElement>(`mark.${HIT_CLASS}`)) {
    const parent = mark.parentNode

    if (!parent) {
      continue
    }

    while (mark.firstChild) {
      parent.insertBefore(mark.firstChild, mark)
    }

    parent.removeChild(mark)
  }
}

/** Case-insensitive occurrences of any term, merged so overlapping matches (a
 *  phrase and its own word) become one run. Plain substring scanning instead of
 *  a regex keeps user input like `a+b` or `c[0]` from needing escaping. */
export function findTermRanges(text: string, terms: readonly string[]): TermRange[] {
  const haystack = text.toLowerCase()
  const ranges: TermRange[] = []

  for (const term of terms) {
    const needle = term.trim().toLowerCase()

    if (!needle) {
      continue
    }

    const step = Math.max(1, needle.length)

    for (let at = haystack.indexOf(needle); at !== -1; at = haystack.indexOf(needle, at + step)) {
      ranges.push({ end: at + needle.length, start: at })
    }
  }

  ranges.sort((a, b) => a.start - b.start || b.end - a.end)

  const merged: TermRange[] = []

  for (const range of ranges) {
    const last = merged.at(-1)

    if (last && range.start < last.end) {
      last.end = Math.max(last.end, range.end)

      continue
    }

    merged.push({ ...range })
  }

  return merged
}

/**
 * Mark every occurrence inside one text node; returns the marks it added.
 */
function wrapTextNode(node: Text, terms: readonly string[]): HTMLElement[] {
  const text = node.nodeValue ?? ''
  const ranges = findTermRanges(text, terms)

  if (!ranges.length) {
    return []
  }

  const fragment = document.createDocumentFragment()
  const marks: HTMLElement[] = []
  let cursor = 0

  for (const range of ranges) {
    if (range.start > cursor) {
      fragment.appendChild(document.createTextNode(text.slice(cursor, range.start)))
    }

    const mark = document.createElement('mark')

    mark.className = HIT_CLASS
    mark.textContent = text.slice(range.start, range.end)
    fragment.appendChild(mark)
    marks.push(mark)
    cursor = range.end
  }

  if (cursor < text.length) {
    fragment.appendChild(document.createTextNode(text.slice(cursor)))
  }

  node.parentNode?.replaceChild(fragment, node)

  return marks
}

export interface HighlightOptions {
  /** Stop after this many marks. A page-wide highlight on a big around-page
   *  must stay bounded: thousands of `<mark>` insertions per pass per click is
   *  the DOM churn that crashed the renderer (render-process-gone) on repeated
   *  clicks, and only the first visible mark matters for landing. */
  limit?: number
}

/**
 * Mark every occurrence of `terms` inside `root`. Returns how many marks were
 * added; the caller can retry while a just-mounted message is still rendering.
 * Marks are cleared on the next call and after `durationMs`.
 */
export function highlightTerms(
  root: Element,
  terms: readonly string[],
  durationMs = 30000,
  options: HighlightOptions = {}
): number {
  if (!terms.length || !root.isConnected) {
    return 0
  }

  ensureStyle()
  clearTermHighlights()

  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      const parent = node.parentElement

      if (!parent || parent.closest(`mark.${HIT_CLASS}`) || SKIP_TAGS.has(parent.tagName)) {
        return NodeFilter.FILTER_REJECT
      }

      return (node.nodeValue ?? '').trim() ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT
    }
  })

  const nodes: Text[] = []

  while (walker.nextNode()) {
    nodes.push(walker.currentNode as Text)
  }

  const limit = options.limit ?? Number.POSITIVE_INFINITY
  let count = 0

  for (const node of nodes) {
    if (count >= limit) {
      break
    }

    count += wrapTextNode(node, terms).length
  }

  if (count) {
    timer = window.setTimeout(clearTermHighlights, durationMs)
  }

  return count
}
