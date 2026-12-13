/**
 * Renderer-side find-in-page that scopes matches to the CURRENT VIEW — the
 * active chat surface — instead of the whole document.
 *
 * Background. Electron's `webContents.findInPage` searches the renderer's
 * entire DOM. The desktop chat shell mounts every ever-active chat surface
 * simultaneously (see apps/desktop/AGENTS.md and the keep-alive comment in
 * apps/desktop/src/app/chat/index.tsx), so a global search matches across
 * every conversation, every background tile, and every other pane that
 * happens to render a transcript. That is not what the user expects when
 * they press ⌘F in a chat — they expect to search the chat they are reading
 * (#81726).
 *
 * Strategy. At bar-open time, capture the active chat surface element and
 * remember it for the lifetime of the find bar. Subsequent queries highlight
 * only text nodes inside that subtree. ⌘G / ⌘⇧G step between highlights
 * inside the same subtree. Closing the bar unwraps the highlights. If a
 * keep-alive tab flip hides the captured surface while the bar stays open
 * (the route didn't change, so the FindBar's pathname cleanup never ran),
 * the scope re-resolves to the new foreground surface — "find wherever the
 * user is reading" holds across a flip, not just at open time (#81726).
 *
 * "Current view" is the foreground `[data-chat-surface]` element after
 * filtering out inactive keep-alive tabs. That is the same policy every
 * other document-wide lookup obeys (see pane-visibility.ts), so this can be
 * reasoned about as "find wherever the user is reading".
 *
 * Implementation notes:
 * - The match is PAINTED with the CSS Custom Highlight API: a Range over the
 *   matched characters, registered under a highlight name and styled by a
 *   `::highlight()` rule. That is a paint-only construct — it touches no node,
 *   so the transcript's DOM stays exactly as the framework built it.
 * - The `<mark class="find-hit">` elements are POSITION MARKERS: they carry
 *   the matched text in `data-find-match` and no text of their own, and they
 *   sit as siblings of the text node. The active match is a single attribute
 *   toggle on one of them. We re-derive the active ordinal on every step
 *   instead of keeping a counter, so a stale count after a DOM mutation
 *   self-heals on the next search.
 * - Nothing may re-parent or merge the text nodes. React holds each of them as
 *   the anchor for its next commit — `parent.insertBefore(newNode, anchor)` to
 *   place a sibling, `parent.removeChild(anchor)` to drop one — and that only
 *   works while the node stays a child of the element React rendered it into.
 *   Wrapping the match in an element re-parents the node; `parent.normalize()`
 *   merges it away. Either one makes the next commit throw NotFoundError and
 *   blanks the panel until a manual retry. See the note above
 *   `HIGHLIGHT_NAME` for the full story.
 * - The transcript is React-owned and re-renders while the bar is open —
 *   assistant responses stream through `markdown-text.tsx`, which rebuilds
 *   the markdown DOM on every delta, and a new message is appended whenever
 *   the assistant answers. React does not know about the markers we insert,
 *   so a re-render of a region whose text or structure changed detaches them
 *   (React re-allocates those nodes) while leaving markers in untouched
 *   regions intact. To keep highlights consistent across those renders we
 *   watch the captured scope with a MutationObserver and re-apply the wrap
 *   whenever the live text and the markers stop lining up — but ONLY then, so
 *   a responsive render that left every marker in place costs nothing and an
 *   append that adds no matching text is a no-op. The observer is gated off
 *   while WE are mutating (a re-entrancy flag), coalesced to one re-apply per
 *   microtask, and torn down when the bar closes (#81726).
 * - We do NOT call `webContents.findInPage` from here. That bridge still
 *   exists for multi-window secondary sessions (each window searches its
 *   own webContents), but for the primary window it cannot be scoped, so
 *   the renderer-side walker is the only path that satisfies the issue.
 */

import { queryVisible } from '@/components/pane-shell/pane-visibility'

const SCOPE_SELECTOR = '[data-chat-surface]'
const HIGHLIGHT_CLASS = 'find-hit'
const ACTIVE_ATTR = 'data-find-active'
const ROOT_ATTR = 'data-find-root'

// ── How a match is marked ───────────────────────────────────────────────────
// The transcript is React-owned. React's fiber keeps a reference to the text
// node it rendered and uses that node as the anchor for its next commit —
// `parent.insertBefore(newNode, anchor)` to place a sibling,
// `parent.removeChild(anchor)` to drop one. That anchor only works while the
// node stays a child of the element React rendered it into.
//
// So the walker must not move the node. Wrapping the match in a `<mark>` puts
// the text node inside the wrapper, which re-parents it and breaks the anchor
// the same way replacing it did; merging the run back afterwards
// (`parent.normalize()`) detached it a third way. Any of the three throws
// NotFoundError on React's next commit and blanks the panel.
//
// The match is therefore painted with the CSS Custom Highlight API: a Range
// over the text, registered under a highlight name, styled by a `::highlight()`
// rule. That is a paint-only construct — it touches no node, so React's tree
// is exactly as it left it.
//
// The `<mark>` element stays as the find hit's position marker (the bar's
// active-match tracking and the scroll-into-view need an element), but it is
// inserted as a SIBLING of the text node and carries no text of its own: the
// matched characters stay in the node React owns.
//
// Ranges are live: when React re-renders the region, the range follows the
// text it covered, and the observer re-applies the highlight for the new
// markup.
const HIGHLIGHT_NAME = 'hermes-find-hit'
const ACTIVE_HIGHLIGHT_NAME = 'hermes-find-active'

/** The CSS Custom Highlight API is present in every current Chromium; the
 *  fallback keeps the search usable (count and stepping) where it is not. */
function supportsCssHighlights(): boolean {
  return typeof CSS !== 'undefined' && 'highlights' in CSS && typeof Highlight !== 'undefined'
}

/** The live ranges of the current query, in document order. */
let hitRanges: Range[] = []

/** Paint the ranges. Split out so the active match can be painted on top. */
function paintHighlights(ranges: Range[], active: Range | null): void {
  if (!supportsCssHighlights()) {
    return
  }

  CSS.highlights.delete(HIGHLIGHT_NAME)
  CSS.highlights.delete(ACTIVE_HIGHLIGHT_NAME)

  if (ranges.length) {
    CSS.highlights.set(HIGHLIGHT_NAME, new Highlight(...ranges))
  }

  if (active) {
    CSS.highlights.set(ACTIVE_HIGHLIGHT_NAME, new Highlight(active))
  }
}

// ── Re-render watch ─────────────────────────────────────────────────────────
// The transcript is React-owned and re-renders under us (streaming markdown,
// message append). React doesn't know about our `<mark>`s, so a render that
// re-allocates a region detaches the marks in that region. We watch the scope
// and re-wrap when an unmarked occurrence of the active query appears.
//
// `applying` is the re-entrancy guard: it's set for the whole synchronous
// re-apply, and any observer callback that fires during it flips `pending`
// so we take one more look afterwards instead of recursing infinitely. All
// observer work is coalesced to a single microtask so a burst of mutations
// (one streaming delta) lands as one re-apply.
let observer: MutationObserver | null = null
let scopeRoot: HTMLElement | null = null
let activeQuery = ''
let lastActiveOrdinal = 0
let applying = false
let pending = false
let scheduled = false

/**
 * The element the open FindBar should search. Captured at bar-open time and
 * reused for every query / step until the bar closes. Reading the visible
 * chat surface here means the scope follows the user's current focus —
 * pressing ⌘F in chat A searches chat A even if the route later flips to
 * chat B before the user finishes typing (a typed query still targets A;
 * route-change cleanup in FindBar closes the bar first).
 */
export function resolveCurrentFindScope(): HTMLElement | null {
  return queryVisible<HTMLElement>(SCOPE_SELECTOR)
}

/** Capture the current view as the find scope. Called when the bar opens. */
export function captureFindScope(): HTMLElement | null {
  const root = resolveCurrentFindScope()

  if (root) {
    root.setAttribute(ROOT_ATTR, '')
  }

  resetScopeState()
  scopeRoot = root

  return root
}

/** Forget a past scope: stop watching it and drop any queued re-apply. Called
 *  whenever the bar re-opens or closes so state never leaks across searches. */
function resetScopeState(): void {
  observer?.disconnect()
  observer = null
  scopeRoot = null
  activeQuery = ''
  lastActiveOrdinal = 0
  applying = false
  pending = false
  scheduled = false
}

/**
 * The scope captured by the open bar, or null if none is active.
 *
 * When the captured surface was hidden by a keep-alive tab flip (the bar only
 * closes on a ROUTE change, so a flip keeps it open over a now-inactive pane),
 * re-resolves to the foreground surface instead of going dead — otherwise
 * every query reports 0/0 and ⌘G becomes a no-op on the surface the user is
 * actually reading (#81726).
 */
export function currentFindScope(): HTMLElement | null {
  const roots = document.querySelectorAll<HTMLElement>(`[${ROOT_ATTR}]`)

  for (const root of roots) {
    if (!isElementInHiddenPane(root)) {
      return root
    }
  }

  if (roots.length === 0) {
    // No captured scope — the bar was never opened, or releaseFindScope
    // already tore it down. Nothing to re-target to.
    return null
  }

  // Every marked root is hidden — the captured surface lost a tab flip while
  // the bar stayed open. Move the scope to the now-foreground surface.
  return retargetFindScope(roots)
}

/**
 * Move the find scope to the foreground chat surface after a keep-alive tab
 * flip hid the captured one. Clears the old surface's highlights and marker
 * (they'd otherwise resurface as stray marks when its tab is revisited), then
 * stamps `data-find-root` on the new surface so the walker keeps searching
 * where the user is now reading. Returns the new scope, or null when no chat
 * surface is visible (the user flipped to a non-chat pane — nothing on screen
 * qualifies as a view).
 */
function retargetFindScope(roots: NodeListOf<HTMLElement>): HTMLElement | null {
  const foreground = resolveCurrentFindScope()

  if (!foreground) {
    return null
  }

  for (const root of roots) {
    if (root === foreground) {
      continue
    }

    clearHighlights(root)
    root.removeAttribute(ROOT_ATTR)
  }

  // The re-render watcher is still observing the OLD root; detach it so the
  // next performScopedFind re-attaches to the new scope (ensureObserver only
  // trusts an observer whose root matches scopeRoot).
  stopObserver()
  scopeRoot = foreground
  foreground.setAttribute(ROOT_ATTR, '')

  return foreground
}

/** Same predicate pane-visibility exposes, kept local so this module is
 *  independently testable without an import cycle in the renderer. */
function isElementInHiddenPane(element: Element): boolean {
  return Boolean(element.closest('[data-pane-hidden]'))
}

/**
 * Walk `root`'s text nodes in document order and locate every
 * (case-insensitive) occurrence of `query`.
 *
 * The match is located with a Range over the text node — no node is split,
 * moved, replaced, or merged. That matters because the transcript is
 * React-owned: React holds the text node as the anchor for its next commit,
 * and any change to the node's parent breaks that anchor (see the note at
 * the top of this file).
 *
 * Two things come back for every match:
 * - the Range, which paints the match through the CSS Custom Highlight API
 * - a `<mark>` element inserted as a SIBLING of the text node, carrying no
 *   text, used as the position marker for the active-match tracking and the
 *   scroll-into-view
 *
 * Both are in document order — the same order the step functions walk.
 */
function highlightMatches(root: Element, query: string): HTMLElement[] {
  const marks: HTMLElement[] = []
  const ranges: Range[] = []
  const lowerQuery = query.toLowerCase()

  if (!lowerQuery) {
    return marks
  }

  // Collect the text nodes first, then search them. A TreeWalker gives the
  // nodes in document order without us having to walk siblings by hand, and
  // it never mutates anything.
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  const textNodes: Text[] = []

  while (walker.nextNode()) {
    const node = walker.currentNode as Text

    if (!node.parentElement || shouldSkipElement(node.parentElement)) {
      continue
    }

    textNodes.push(node)
  }

  for (const textNode of textNodes) {
    const nodeValue = textNode.nodeValue ?? ''
    const lower = nodeValue.toLowerCase()
    let from = 0
    // Where the next marker goes. Every marker for this text node sits right
    // after it, and each new one goes AFTER the previous — inserting them all
    // at `textNode.nextSibling` would reverse their order, and the step
    // functions walk the marks in document order.
    let anchor: Node | null = textNode

    while (from <= lower.length - lowerQuery.length) {
      const idx = lower.indexOf(lowerQuery, from)

      if (idx === -1) {
        break
      }

      const range = document.createRange()

      range.setStart(textNode, idx)
      range.setEnd(textNode, idx + lowerQuery.length)
      ranges.push(range)

      // The position marker sits NEXT TO the text node, never around it.
      const mark = document.createElement('mark')

      mark.className = HIGHLIGHT_CLASS
      mark.dataset.findMatch = nodeValue.slice(idx, idx + lowerQuery.length)
      textNode.parentNode?.insertBefore(mark, anchor.nextSibling)
      anchor = mark
      marks.push(mark)

      from = idx + lowerQuery.length
    }
  }

  hitRanges = ranges

  return marks
}

/** Elements we never want to descend into during a search. Mirrors the
 *  filter the TreeWalker applied in the original design. */
function shouldSkipElement(el: Element): boolean {
  const tag = el.tagName

  if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT') {
    return true
  }

  if (el.closest(`mark.${HIGHLIGHT_CLASS}`)) {
    return true
  }

  if (el.closest('[role="search"]')) {
    return true
  }

  return false
}

/**
 * True when `root` contains an occurrence of `query` that is NOT inside one
 * of our find-hit marks. Read-only counterpart of `highlightMatches` with
 * the identical skip rules, used by the findNext fast path to verify that
 * the existing marks still cover every match — a stale mark from an earlier
 * query can satisfy the per-mark text comparison yet leave live occurrences
 * unwrapped, and stepping on that set would never highlight them.
 */
/**
 * Count the (case-insensitive) occurrences of `query` in `root`'s text.
 *
 * The matches are painted with Ranges, so the text itself is never altered:
 * every occurrence in the live text is an occurrence the find has to cover.
 * Counting them is therefore the direct test for "the marks still cover every
 * match" — a mark set that no longer lines up with the text (a re-render
 * re-allocated the region, an external write changed it) counts differently
 * and the search re-applies.
 */
function countOccurrences(root: Element, query: string): number {
  const lowerQuery = query.toLowerCase()

  if (!lowerQuery) {
    return 0
  }

  let count = 0
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)

  while (walker.nextNode()) {
    const node = walker.currentNode as Text
    const parent = node.parentElement

    if (parent && shouldSkipElement(parent)) {
      continue
    }

    const lower = node.nodeValue?.toLowerCase() ?? ''
    let from = 0

    while (from <= lower.length - lowerQuery.length) {
      const idx = lower.indexOf(lowerQuery, from)

      if (idx === -1) {
        break
      }

      count += 1
      from = idx + lowerQuery.length
    }
  }

  return count
}

/**
 * Remove every find-hit mark we previously added.
 *
 * The marks are position markers we inserted as siblings; they carry no text
 * of their own, so removing one cannot disturb the text around it. Nothing
 * else is touched: in particular this does NOT call `parent.normalize()`,
 * which would merge React's text nodes into one and detach the anchor React
 * holds for its next commit.
 */
function clearHighlights(root: Element): void {
  const marks = root.querySelectorAll<HTMLElement>(`mark.${HIGHLIGHT_CLASS}`)

  for (const mark of marks) {
    mark.remove()
  }

  hitRanges = []
  paintHighlights([], null)
}

/**
 * Mark one element as the active match, paint it with the active highlight,
 * and scroll it into view.
 *
 * `index` is the match's position in the hit list; the ranges are in the
 * same order as the marks, so it selects the range to paint on top.
 */
function setActiveMark(mark: HTMLElement | null, index = -1): void {
  document.querySelectorAll(`mark[${ACTIVE_ATTR}]`).forEach(el => el.removeAttribute(ACTIVE_ATTR))

  const active = index >= 0 && index < hitRanges.length ? hitRanges[index] : null

  paintHighlights(hitRanges, active)

  if (!mark) {
    return
  }

  mark.setAttribute(ACTIVE_ATTR, '')

  // Block: 'nearest' so a match already on screen doesn't twitch, but a
  // match below the fold scrolls into view instead of silently landing off-
  // screen. Inline: 'nearest' for the same reason. Guarded: jsdom does not
  // implement scrollIntoView, and the bar still needs to highlight even
  // when the renderer side has no layout (tests, headless boot, …).
  if (typeof mark.scrollIntoView === 'function') {
    mark.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }
}

/** Result of a find / step — the same shape the bar already shows. */
export interface ScopedFindResult {
  count: number
  activeOrdinal: number
}

export interface ScopedFindOptions {
  forward: boolean
  findNext: boolean
}

const DEFAULT_RESULT: ScopedFindResult = { count: 0, activeOrdinal: 0 }

/**
 * Run a scoped find against `root`. When `findNext` is true, advance / step
 * the active mark without re-highlighting (the query has not changed). When
 * false, drop prior highlights and re-wrap matches for `query`.
 *
 * Returns the (count, activeOrdinal) the bar should display. Returning a
 * plain object instead of pushing into the store keeps this helper testable
 * without a nanostores harness — the store wires it up.
 */
export function performScopedFind(root: Element, query: string, options: ScopedFindOptions): ScopedFindResult {
  if (!query) {
    clearHighlights(root)
    setActiveMark(null)
    // No query, no marks to maintain — stop watching and forget the query.
    activeQuery = ''
    lastActiveOrdinal = 0
    stopObserver()

    return DEFAULT_RESULT
  }

  const existingMarks = [...root.querySelectorAll<HTMLElement>(`mark.${HIGHLIGHT_CLASS}`)]

  // The marks store the ORIGINAL-CASE source slice (`highlightMatches` writes
  // it to `data-find-match`), so byte-equality against the typed query fails
  // on the first match whose casing differs — 'Hermes' for 'hermes',
  // sentence-initial capitals, ALL-CAPS. Without the case-insensitive
  // comparison, every Enter/⌘G step re-wraps all highlights,
  // `data-find-active` is lost on the fresh DOM, and the active ordinal
  // resets to 1 forever (triage finding on #81778).
  //
  // The per-mark comparison alone is not enough: a stale mark from an earlier
  // query that survived a raced re-wrap (or external DOM writes) can match the
  // current query case-insensitively while the mark set no longer covers every
  // match — stepping would walk old highlights and never wrap the live ones.
  // Only step when every mark is one of ours AND the live text holds exactly
  // as many occurrences as there are marks (review finding on #81778).
  const sameQuery =
    options.findNext &&
    existingMarks.length > 0 &&
    existingMarks.every(mark => mark.getAttribute('data-find-match')?.toLowerCase() === query.toLowerCase()) &&
    countOccurrences(root, query) === existingMarks.length

  let marks = existingMarks

  if (!sameQuery) {
    // Mutate under the re-entrancy guard so the re-render watcher doesn't
    // fire on the marks WE are replacing (it has nothing to repair yet).
    applying = true

    try {
      clearHighlights(root)
      marks = highlightMatches(root, query)
    } finally {
      applying = false
    }
  }

  if (marks.length === 0) {
    setActiveMark(null)
    // A query that matches nothing has nothing to maintain.
    activeQuery = ''
    lastActiveOrdinal = 0
    stopObserver()

    return DEFAULT_RESULT
  }

  const previousActive = root.querySelector<HTMLElement>(`mark[${ACTIVE_ATTR}]`)
  let nextIndex = 0

  if (previousActive) {
    const previousIndex = marks.indexOf(previousActive)

    if (previousIndex !== -1) {
      nextIndex = options.forward
        ? (previousIndex + 1) % marks.length
        : (previousIndex - 1 + marks.length) % marks.length
    }
  } else if (!options.forward) {
    // Entering find mode backwards (Shift+Enter on first press): land on the
    // last match, matching browser convention.
    nextIndex = marks.length - 1
  }

  setActiveMark(marks[nextIndex] ?? null, nextIndex)

  // A live search must survive React re-rendering the transcript under us.
  // Remember the query + active position and start watching the scope; the
  // observer re-wraps when a render detaches our marks and re-activates the
  // same ordinal so the user's place doesn't reset to match #1 on the next
  // streamed token.
  activeQuery = query
  lastActiveOrdinal = nextIndex + 1
  ensureObserver(root)

  return { count: marks.length, activeOrdinal: nextIndex + 1 }
}

// ── Re-apply on React re-render ─────────────────────────────────────────────
/**
 * Attach the scope watcher, if it isn't already attached. Only observes the
 * current scope; a fresh `captureFindScope` (or close) detaches it.
 */
function ensureObserver(root: Element): void {
  if (observer && scopeRoot === root) {
    return
  }

  stopObserver()
  observer = new MutationObserver(() => scheduleReapply())
  observer.observe(root, { childList: true, subtree: true })
}

function stopObserver(): void {
  observer?.disconnect()
  observer = null
}

/**
 * Coalesce a mutation burst (one streaming delta) into a single re-apply that
 * runs on the next microtask. A no-op when the marks still cover the query —
 * React reusing an untouched region doesn't need any work.
 */
function scheduleReapply(): void {
  if (applying) {
    // A mutation landed while we were mutating the tree. We'll look again
    // once this apply finishes rather than recursing now.
    pending = true

    return
  }

  if (scheduled || !scopeRoot || !activeQuery) {
    return
  }

  scheduled = true

  queueMicrotask(() => {
    scheduled = false

    if (applying || !scopeRoot || !activeQuery) {
      return
    }

    // Nothing to repair: the live text still holds exactly as many
    // occurrences as there are marks (React only touched a region that
    // doesn't match the query).
    const marks = scopeRoot.querySelectorAll(`mark.${HIGHLIGHT_CLASS}`)

    if (countOccurrences(scopeRoot, activeQuery) === marks.length) {
      return
    }

    reapplying(scopeRoot)
  })
}

/**
 * Re-wrap every occurrence in the scope after React detached our previous
 * marks, re-activating the position the user was on. Runs with `applying` set
 * so the observer ignores the mutations WE make, then drains any `pending`
 * mutation that arrived during the apply.
 */
function reapplying(root: HTMLElement): void {
  const restoreOrdinal = lastActiveOrdinal

  applying = true

  try {
    clearHighlights(root)
    const marks = highlightMatches(root, activeQuery)

    if (marks.length === 0) {
      return
    }

    // Re-activate the same ordinal the user last stood on, clamped to the
    // re-wrapped set, so a mid-stream re-render doesn't bounce their place
    // back to match #1.
    const nextIndex = Math.min(restoreOrdinal - 1, marks.length - 1)
    setActiveMark(marks[nextIndex] ?? null, nextIndex)
    lastActiveOrdinal = nextIndex + 1
  } finally {
    applying = false
  }

  if (pending) {
    pending = false
    scheduleReapply()
  }
}

/** Tear down highlights and the scope marker — called when the bar closes. */
export function releaseFindScope(): void {
  const roots = document.querySelectorAll<HTMLElement>(`[${ROOT_ATTR}]`)

  for (const root of roots) {
    clearHighlights(root)
    root.removeAttribute(ROOT_ATTR)
  }

  setActiveMark(null)
  resetScopeState()
}
