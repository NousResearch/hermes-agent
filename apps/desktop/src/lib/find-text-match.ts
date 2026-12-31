/**
 * Text matching + highlighting for the renderer-side find walker
 * (find-in-page-scope.ts).
 *
 * Matches are found on the TEXT OF A BLOCK, not of a single text node.
 * Syntax-highlighted code (Shiki source, tokenized diffs) and rich Markdown
 * split one visual line into many inline elements — `const value` is a
 * keyword `<span>` plus an identifier `<span>` — so a per-text-node search
 * misses any phrase that crosses a token. We concatenate the text nodes of one
 * block (everything up to the next block-level element or explicit row
 * boundary), match on that string, then wrap each touched text node's slice in
 * its own `<mark>`. The pieces of one match are one logical hit: the first
 * piece is a plain `mark.find-hit`, the rest carry `data-find-cont`, so the
 * grouping is re-derivable from the DOM alone (no side table to go stale).
 */

export const HIGHLIGHT_CLASS = 'find-hit'
/** On every piece of a multi-node match after the first. */
export const CONTINUATION_ATTR = 'data-find-cont'
/** A row element whose index in a windowed view is the attribute value. Also a
 *  block boundary: adjacent diff rows have no newline text between them. */
export const FIND_ROW_ATTR = 'data-find-row'
/** A container whose text begins at the given row of a windowed view; later
 *  rows inside it are separated by `\n` text (a Shiki chunk). */
export const FIND_ROW_START_ATTR = 'data-find-row-start'

const MARK_SELECTOR = `mark.${HIGHLIGHT_CLASS}`

/** Phrasing elements that continue the surrounding block's text. Anything else
 *  (p, div, li, td, pre, br, …) starts a new block, so a match never joins text
 *  across visual lines or table cells. */
const INLINE_TAGS = new Set([
  'A',
  'ABBR',
  'B',
  'BDI',
  'BDO',
  'CITE',
  'CODE',
  'DATA',
  'DEL',
  'DFN',
  'EM',
  'FONT',
  'I',
  'INS',
  'KBD',
  'LABEL',
  'MARK',
  'Q',
  'S',
  'SAMP',
  'SMALL',
  'SPAN',
  'STRONG',
  'SUB',
  'SUP',
  'TIME',
  'U',
  'VAR'
])

interface TextSegment {
  end: number
  /** Inside one of our find-hit marks. */
  marked: boolean
  node: Text
  start: number
}

export interface TextBlock {
  segments: TextSegment[]
  text: string
}

/** One logical hit: its mark pieces in document order, where it starts in its
 *  block, and that block's text (windowed views derive the row from it). */
export interface MatchGroup {
  blockText: string
  marks: HTMLElement[]
  start: number
}

/**
 * Case-fold without changing length, so offsets in the folded string index the
 * original. `toLowerCase` can expand a code unit (`İ` → `i̇`); such units are
 * kept as-is rather than shifting every later offset.
 */
export function foldCase(text: string): string {
  const lower = text.toLowerCase()

  if (lower.length === text.length) {
    return lower
  }

  let out = ''

  for (const unit of text.split('')) {
    const folded = unit.toLowerCase()
    out += folded.length === 1 ? folded : unit
  }

  return out
}

/** Non-overlapping start offsets of `foldedQuery` in `text`. */
export function findOccurrences(text: string, foldedQuery: string): number[] {
  const starts: number[] = []

  if (!foldedQuery) {
    return starts
  }

  const folded = foldCase(text)

  for (let at = folded.indexOf(foldedQuery); at !== -1; at = folded.indexOf(foldedQuery, at + foldedQuery.length)) {
    starts.push(at)
  }

  return starts
}

function isSkipped(el: Element): boolean {
  const tag = el.tagName

  return tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || el.matches('[role="search"]')
}

/** Inline elements that still render as their own line: a windowed row, or a
 *  phrasing tag made block-level by a layout utility (a Shiki chunk's
 *  `<code class="block">`, a `<span class="flex">` row). Adjacent ones have no
 *  newline text between them, so joining them would invent cross-line hits. */
const BLOCK_BOUNDARY_SELECTOR = `[${FIND_ROW_ATTR}], .block, .flex, .grid`

function isInline(el: Element): boolean {
  return INLINE_TAGS.has(el.tagName) && !el.matches(BLOCK_BOUNDARY_SELECTOR)
}

function isHighlight(el: Element): boolean {
  return el.tagName === 'MARK' && el.classList.contains(HIGHLIGHT_CLASS)
}

/** Split `root`'s searchable text into blocks (see module doc). */
export function collectTextBlocks(root: Element): TextBlock[] {
  const blocks: TextBlock[] = []
  let current: TextBlock = { segments: [], text: '' }

  const flush = () => {
    if (current.segments.length > 0) {
      blocks.push(current)
    }

    current = { segments: [], text: '' }
  }

  const visit = (parent: Node, marked: boolean) => {
    for (let child = parent.firstChild; child; child = child.nextSibling) {
      if (child.nodeType === Node.TEXT_NODE) {
        const value = child.nodeValue ?? ''

        if (value) {
          const start = current.text.length

          current.segments.push({ end: start + value.length, marked, node: child as Text, start })
          current.text += value
        }

        continue
      }

      if (child.nodeType !== Node.ELEMENT_NODE) {
        continue
      }

      const el = child as Element

      if (isSkipped(el)) {
        flush()

        continue
      }

      if (isInline(el)) {
        visit(el, marked || isHighlight(el))

        continue
      }

      flush()
      visit(el, marked)
      flush()
    }
  }

  visit(root, Boolean(root.closest(MARK_SELECTOR)))
  flush()

  return blocks
}

interface PendingWrap {
  first: boolean
  from: number
  group: MatchGroup
  to: number
}

/** Replace `node` with text + mark pieces for each (ascending) range. */
function wrapRanges(node: Text, ranges: readonly PendingWrap[]): void {
  const parent = node.parentNode
  const value = node.nodeValue ?? ''

  if (!parent) {
    return
  }

  const fragment = document.createDocumentFragment()
  let cursor = 0

  for (const range of ranges) {
    if (range.from > cursor) {
      fragment.appendChild(document.createTextNode(value.slice(cursor, range.from)))
    }

    const mark = document.createElement('mark')

    mark.className = HIGHLIGHT_CLASS

    if (!range.first) {
      mark.setAttribute(CONTINUATION_ATTR, '')
    }

    mark.textContent = value.slice(range.from, range.to)
    fragment.appendChild(mark)
    range.group.marks.push(mark)
    cursor = range.to
  }

  if (cursor < value.length) {
    fragment.appendChild(document.createTextNode(value.slice(cursor)))
  }

  parent.replaceChild(fragment, node)
}

/**
 * Wrap every (case-insensitive) occurrence of `query` under `root`, matching
 * across adjacent inline text nodes. Returns the hits in document order. Each
 * text node is replaced at most once (all its slices in one fragment), so no
 * node identity is invalidated mid-walk.
 */
export function highlightMatches(root: Element, query: string): MatchGroup[] {
  const foldedQuery = foldCase(query)
  const groups: MatchGroup[] = []

  if (!foldedQuery) {
    return groups
  }

  for (const block of collectTextBlocks(root)) {
    const starts = findOccurrences(block.text, foldedQuery)

    if (starts.length === 0) {
      continue
    }

    // Map preserves first-insertion order = document order of the nodes.
    const wraps = new Map<Text, PendingWrap[]>()
    const { segments } = block
    // Starts and segments are both ascending and matches never overlap, so one
    // forward-only cursor visits each segment O(1) times per match touching it
    // — O(matches + segments) per block, not their product.
    let cursor = 0

    for (const start of starts) {
      const end = start + foldedQuery.length
      const group: MatchGroup = { blockText: block.text, marks: [], start }
      let first = true

      groups.push(group)

      while (cursor < segments.length && segments[cursor]!.end <= start) {
        cursor++
      }

      for (let index = cursor; index < segments.length && segments[index]!.start < end; index++) {
        const segment = segments[index]!
        const list = wraps.get(segment.node) ?? []

        list.push({
          first,
          from: Math.max(start, segment.start) - segment.start,
          group,
          to: Math.min(end, segment.end) - segment.start
        })
        wraps.set(segment.node, list)
        first = false
      }
    }

    for (const [node, ranges] of wraps) {
      wrapRanges(node, ranges)
    }
  }

  return groups
}

/** The hits currently in the DOM under `root`, grouped by continuation. */
export function markGroups(root: Element): HTMLElement[][] {
  const groups: HTMLElement[][] = []

  for (const mark of markPieces(root)) {
    const last = groups.at(-1)

    if (last && mark.hasAttribute(CONTINUATION_ATTR)) {
      last.push(mark)
    } else {
      groups.push([mark])
    }
  }

  return groups
}

/** The text of one hit (all its pieces). */
export const groupText = (marks: readonly HTMLElement[]): string => marks.map(mark => mark.textContent).join('')

/**
 * True when `root` holds an occurrence of `query` with any part NOT inside one
 * of our marks. Read-only counterpart of `highlightMatches` with identical
 * block rules, so "nothing to repair" and "everything wrapped" agree exactly.
 */
export function hasUnmarkedMatch(root: Element, query: string): boolean {
  const foldedQuery = foldCase(query)

  if (!foldedQuery) {
    return false
  }

  for (const { segments, text } of collectTextBlocks(root)) {
    // Same forward-only walk as highlightMatches.
    let cursor = 0

    for (const start of findOccurrences(text, foldedQuery)) {
      const end = start + foldedQuery.length

      while (cursor < segments.length && segments[cursor]!.end <= start) {
        cursor++
      }

      for (let index = cursor; index < segments.length && segments[index]!.start < end; index++) {
        if (!segments[index]!.marked) {
          return true
        }
      }
    }
  }

  return false
}

/** Every mark piece under `root`, in document order. */
export const markPieces = (root: Element): HTMLElement[] => [...root.querySelectorAll<HTMLElement>(MARK_SELECTOR)]

/** Remove the find-hit marks under `root` (all but `keep`), restoring the original text. */
export function clearHighlights(root: Element, keep?: ReadonlySet<Element>): void {
  const parents = new Set<Node>()

  for (const mark of markPieces(root)) {
    const parent = mark.parentNode

    if (!parent || keep?.has(mark)) {
      continue
    }

    while (mark.firstChild) {
      parent.insertBefore(mark.firstChild, mark)
    }

    parent.removeChild(mark)
    parents.add(parent)
  }

  for (const parent of parents) {
    parent.normalize()
  }
}
