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
 * Preview panes. A file preview (rendered Markdown, source, diff) renders in
 * the app's own DOM and stamps its content root with
 * `data-find-scope="preview"`. When that pane owns focus — DOM focus inside
 * it, or it is the layout zone the user last clicked (`$activeTreeGroup`,
 * passed in as `activeGroupId` so this module stays store-free) — the scope
 * is the preview's content instead of the chat (#174650). Everything else
 * (highlights, ⌘G stepping, re-render watch, Escape teardown) is the same
 * walker. Frame-hosted content (PDF iframe, web `<webview>`) is not
 * reachable from the renderer DOM and still falls back to the chat.
 *
 * The scope KIND is fixed when the bar opens. A preview scope stays anchored
 * to its layout zone: when its root unmounts (a file re-read shows the loader,
 * a preview tab switch remounts the content) the scope re-resolves to the
 * preview now in that zone, or to nothing while it loads — never silently to
 * the chat. Kept-alive preview bodies render in a `[data-pane-host]` outside
 * the zone element but repeat its `data-tree-group`, so zone membership is the
 * nearest `[data-tree-group]` of each visible preview root.
 *
 * Windowed views (SourceView, the line-numbered diff) mount only nearby rows;
 * they register their full backing rows (find-virtual-source.ts), and the
 * walker counts matches on that text and reveals a match's row before
 * highlighting it, so a match on line 2000 is reachable from the top. An
 * active ordinal belongs to the backing `rows` it was set on: after a reload,
 * view or tab switch hands over new rows, the next step starts at the first
 * (or last) match instead of carrying a position from another file.
 *
 * Live refresh. While the bar is open, a second watcher (separate from the
 * in-scope re-render watcher) on the scope root's ancestors notices the root
 * being replaced or hidden (file reload, preview tab switch, Rendered/Source/
 * Diff switch, keep-alive flip) and new windowed rows registering. It
 * re-targets and re-paints passively — no scroll — and publishes the new
 * count/ordinal through the `FindScopeListener` the store passes to
 * `captureFindScope`. A query with zero results stays live, so a view that
 * later contains the text lights up without another keystroke.
 *
 * Implementation notes:
 * - We wrap each match in `<mark class="find-hit">` pieces (one per text node
 *   it crosses — see find-text-match.ts) so the active match is a single
 *   attribute toggle. Walking raw text nodes lets us split a node that spans
 *   a match boundary without disturbing the surrounding React tree (text
 *   nodes are inert for React reconciliation until the parent changes).
 * - The active ordinal is the 1-indexed position of the match whose
 *   `<mark>` carries `data-find-active`. We re-derive it on every step instead of
 *   keeping a counter, so a stale count after a DOM mutation self-heals on
 *   the next search.
 * - The transcript is React-owned and re-renders while the bar is open —
 *   assistant responses stream through `markdown-text.tsx`, which rebuilds
 *   the markdown DOM on every delta, and a new message is appended whenever
 *   the assistant answers. React does not know about the `<mark>`s we insert,
 *   so a re-render of a region whose text or structure changed detaches our
 *   marks (React re-allocates those nodes) while leaving marks in untouched
 *   regions intact. To keep highlights consistent across those renders we
 *   watch the captured scope with a MutationObserver and re-apply the wrap
 *   whenever an unmarked occurrence of the query reappears — but ONLY then,
 *   so a responsive render that left every mark in place costs nothing and an
 *   append that adds no matching text is a no-op. The observer is gated off
 *   while WE are mutating (a re-entrancy flag), coalesced to one re-apply per
 *   microtask, and torn down when the bar closes (#81726).
 * - We do NOT call `webContents.findInPage` from here. That bridge still
 *   exists for multi-window secondary sessions (each window searches its
 *   own webContents), but for the primary window it cannot be scoped, so
 *   the renderer-side walker is the only path that satisfies the issue.
 */

import { scrollForReader } from '@/components/assistant-ui/thread/use-thread-resize-pin'
import { queryAllVisible, queryVisible } from '@/components/pane-shell/pane-visibility'

import {
  clearHighlights,
  FIND_ROW_ATTR,
  FIND_ROW_START_ATTR,
  findOccurrences,
  foldCase,
  groupText,
  hasUnmarkedMatch,
  highlightMatches,
  markGroups,
  markPieces,
  type MatchGroup
} from './find-text-match'
import { findVirtualSourceIn, type FoundVirtualSource, onFindVirtualSourceChange } from './find-virtual-source'

const SCOPE_SELECTOR = '[data-chat-surface]'
const PREVIEW_SCOPE_SELECTOR = '[data-find-scope="preview"]'
const TREE_GROUP_ATTR = 'data-tree-group'
const ACTIVE_ATTR = 'data-find-active'
const ROOT_ATTR = 'data-find-root'
const ROW_CONTAINER_SELECTOR = `[${FIND_ROW_ATTR}], [${FIND_ROW_START_ATTR}]`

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
/** The root `observer` watches (may lag `scopeRoot` across a re-target). */
let observedRoot: Element | null = null
let scopeRoot: HTMLElement | null = null
let activeQuery = ''
let lastActiveOrdinal = 0
/** The windowed view's backing rows `lastActiveOrdinal` was set on (null for
 *  a DOM search). A different `rows` reference means another file / view. */
let ordinalRows: null | readonly string[] = null
/** Match count of the last search / repaint, so a render that only DROPPED
 *  matches is still noticed and re-published. */
let lastCount = 0
let applying = false
let pending = false
let scheduled = false

/** What the open bar searches, fixed at open: the chat, or the preview in one
 *  layout zone. A re-resolve (unmount, tab flip) stays within this kind. */
type ScopeAnchor = { kind: 'chat' } | { groupId: null | string; kind: 'preview' }

let scopeAnchor: null | ScopeAnchor = null

/** How the open bar hears about changes it did not ask for. Kept as a
 *  callback so this module stays store-free. */
export interface FindScopeListener {
  /** A passive refresh (reload, view / tab switch, re-render) changed what
   *  the bar should show. */
  onResult: (result: ScopedFindResult) => void
  /** The scope moved to another root without a new ⌘F (preview tab switch,
   *  reload, keep-alive flip). */
  onRetarget?: (root: HTMLElement) => void
}

let listener: FindScopeListener | null = null

/** Where the user is focused when the bar opens. `activeGroupId` is the
 *  layout zone last clicked / focused (`$activeTreeGroup`), which still names
 *  the preview after a click on its non-focusable read view. */
export interface FindScopeHint {
  activeGroupId?: null | string
}

/** The layout zone an element renders in. A kept-alive pane body lives in a
 *  `[data-pane-host]` outside the zone element but repeats its group id, so
 *  the NEAREST `[data-tree-group]` is the zone either way. */
function zoneOf(element: Element): null | string {
  return element.closest(`[${TREE_GROUP_ATTR}]`)?.getAttribute(TREE_GROUP_ATTR) ?? null
}

/** The visible preview content root in zone `groupId` (any zone when null —
 *  a preview rendered outside the layout tree). */
function visiblePreviewInZone(groupId: null | string): HTMLElement | null {
  return (
    queryAllVisible<HTMLElement>(PREVIEW_SCOPE_SELECTOR).find(root => groupId === null || zoneOf(root) === groupId) ??
    null
  )
}

/** The visible preview content root the user is focused in, if any. DOM focus
 *  wins: focus inside a chat surface means the chat, even when the active zone
 *  is stale. With no decisive DOM focus (body, the find bar's own input, or a
 *  control outside the content such as the preview's mode switcher), the
 *  active layout zone decides. */
function resolveFocusedPreviewScope(hint: FindScopeHint): HTMLElement | null {
  const focused = document.activeElement

  if (focused && focused !== document.body && !focused.closest('[role="search"]')) {
    const preview = focused.closest<HTMLElement>(PREVIEW_SCOPE_SELECTOR)

    if (preview && !isElementInHiddenPane(preview)) {
      return preview
    }

    if (focused.closest(SCOPE_SELECTOR)) {
      return null
    }
  }

  return hint.activeGroupId ? visiblePreviewInZone(hint.activeGroupId) : null
}

/**
 * The element the open FindBar should search. Captured at bar-open time and
 * reused for every query / step until the bar closes. A focused file preview
 * wins (see `resolveFocusedPreviewScope`); otherwise the visible chat
 * surface — pressing ⌘F in chat A searches chat A even if the route later
 * flips to chat B before the user finishes typing (a typed query still
 * targets A; route-change cleanup in FindBar closes the bar first).
 */
export function resolveCurrentFindScope(hint: FindScopeHint = {}): HTMLElement | null {
  return resolveFocusedPreviewScope(hint) ?? queryVisible<HTMLElement>(SCOPE_SELECTOR)
}

/** Capture the current view as the find scope. Called when the bar opens;
 *  `scopeListener` receives passive refreshes until `releaseFindScope`. */
export function captureFindScope(
  hint: FindScopeHint = {},
  scopeListener: FindScopeListener | null = null
): HTMLElement | null {
  const root = resolveCurrentFindScope(hint)

  adoptScope(root, scopeListener)

  return root
}

function adoptScope(root: HTMLElement | null, scopeListener: FindScopeListener | null): void {
  if (root) {
    root.setAttribute(ROOT_ATTR, '')
  }

  resetScopeState()
  scopeRoot = root
  scopeAnchor = root?.matches(PREVIEW_SCOPE_SELECTOR) ? { groupId: zoneOf(root), kind: 'preview' } : { kind: 'chat' }
  listener = scopeListener
  startStructureWatch()
}

/** A repeat ⌘F moved the search: the new root (null when nothing is on
 *  screen there) and the existing query's result in it. */
export interface RecapturedFindScope {
  result: ScopedFindResult
  root: HTMLElement | null
}

/**
 * Repeat ⌘F while the bar is open: re-resolve the scope from the user's
 * current focus. Unchanged → null, leaving query, highlights and watchers
 * alone. Changed → clear the old root (marks + marker), detach its watchers,
 * capture the new one and re-run `query` there.
 */
export function recaptureFindScope(hint: FindScopeHint, query: string): null | RecapturedFindScope {
  if (!scopeAnchor) {
    return null
  }

  const next = resolveCurrentFindScope(hint)

  if (next === currentFindScope()) {
    return null
  }

  const keepListener = listener

  releaseFindScope()
  adoptScope(next, keepListener)

  return { result: findInCurrentScope(query, { findNext: false, forward: true }), root: next }
}

/** Forget a past scope: stop watching it and drop any queued re-apply. Called
 *  whenever the bar re-opens or closes so state never leaks across searches. */
function resetScopeState(): void {
  stopObserver()
  stopStructureWatch()
  scopeRoot = null
  scopeAnchor = null
  listener = null
  activeQuery = ''
  lastActiveOrdinal = 0
  ordinalRows = null
  lastCount = 0
  lastRowScan = null
  applying = false
  pending = false
  scheduled = false
}

/**
 * The scope captured by the open bar, or null if none is active.
 *
 * When the captured root was hidden by a keep-alive tab flip (the bar only
 * closes on a ROUTE change, so a flip keeps it open over a now-inactive pane)
 * or unmounted (a preview re-reading its file, a preview tab switch),
 * re-resolves within the captured scope's kind instead of going dead —
 * otherwise every query reports 0/0 and ⌘G becomes a no-op on the view the
 * user is actually reading (#81726). Returns null while nothing of that kind
 * is on screen (a preview still loading) and re-resolves on the next call.
 */
export function currentFindScope(): HTMLElement | null {
  const roots = [...document.querySelectorAll<HTMLElement>(`[${ROOT_ATTR}]`)]

  for (const root of roots) {
    if (!isElementInHiddenPane(root)) {
      return root
    }
  }

  if (roots.length === 0 && (!scopeRoot || scopeRoot.isConnected)) {
    // No captured scope — the bar was never opened, or releaseFindScope
    // already tore it down. Nothing to re-target to.
    return null
  }

  return retargetFindScope(roots)
}

/**
 * Move the find scope to the view now showing in the captured scope's place:
 * the foreground chat surface for a chat scope, the visible preview in the
 * same layout zone for a preview scope. Clears the old roots' highlights and
 * marker (they'd otherwise resurface as stray marks when that tab is
 * revisited), then stamps `data-find-root` on the new root. Returns null —
 * touching nothing, so the anchor survives — when no such view is visible.
 */
function retargetFindScope(roots: readonly HTMLElement[]): HTMLElement | null {
  const foreground =
    scopeAnchor?.kind === 'preview'
      ? visiblePreviewInZone(scopeAnchor.groupId)
      : queryVisible<HTMLElement>(SCOPE_SELECTOR)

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
  watchStructure()
  // The store moves its Escape focus target with the scope.
  listener?.onRetarget?.(foreground)

  return foreground
}

/** Same predicate pane-visibility exposes, kept local so this module is
 *  independently testable without an import cycle in the renderer. */
function isElementInHiddenPane(element: Element): boolean {
  return Boolean(element.closest('[data-pane-hidden]'))
}

/** Mark one hit (all its pieces) as the active match and, unless a passive
 *  re-apply asked not to, scroll it into view. */
function setActiveGroup(marks: null | readonly HTMLElement[], scroll = true): void {
  document.querySelectorAll(`mark[${ACTIVE_ATTR}]`).forEach(el => el.removeAttribute(ACTIVE_ATTR))

  const first = marks?.[0]

  if (!marks || !first) {
    return
  }

  for (const mark of marks) {
    mark.setAttribute(ACTIVE_ATTR, '')
  }

  // Block: 'nearest' so a match already on screen doesn't twitch, but a
  // match below the fold scrolls into view instead of silently landing off-
  // screen. Inline: 'nearest' for the same reason. Guarded: jsdom does not
  // implement scrollIntoView, and the bar still needs to highlight even
  // when the renderer side has no layout (tests, headless boot, …).
  if (scroll && typeof first.scrollIntoView === 'function') {
    // A chat parked at the end would read this scroll as layout and pull back (#175897). Its
    // pinned prompt and composer cover both edges, where 'nearest' would leave the match hidden.
    scrollForReader(first, inTranscript =>
      first.scrollIntoView({ block: inTranscript ? 'center' : 'nearest', inline: 'nearest' })
    )
  }
}

// ── Windowed views ──────────────────────────────────────────────────────────
// Matches in a windowed view are counted on its backing rows; only the mounted
// rows carry marks. A match is addressed as (row, nth occurrence in that row),
// which maps 1:1 onto the DOM hits of a mounted row.

interface RowMatch {
  nth: number
  row: number
}

interface RowHit extends RowMatch {
  marks: HTMLElement[]
}

/** The last whole-file scan. Every step and every window scroll asks for the same matches; a new
 *  file, an edit or a view switch registers a new `rows` array, and another query folds differently. */
let lastRowScan: null | { foldedQuery: string; matches: readonly RowMatch[]; rows: readonly string[] } = null

function rowMatches(rows: readonly string[], query: string): readonly RowMatch[] {
  const foldedQuery = foldCase(query)

  if (lastRowScan?.rows === rows && lastRowScan.foldedQuery === foldedQuery) {
    return lastRowScan.matches
  }

  const matches: RowMatch[] = []

  rows.forEach((text, row) => {
    findOccurrences(text, foldedQuery).forEach((_start, nth) => matches.push({ nth, row }))
  })

  lastRowScan = { foldedQuery, matches, rows }

  return matches
}

function rowContainers(element: Element): HTMLElement[] {
  return [...element.querySelectorAll<HTMLElement>(ROW_CONTAINER_SELECTOR)]
}

/** What a DOM hit adds to its container's first row: nothing in a row element,
 *  the newlines before the hit in a chunk. */
function lineOfHit(container: Element, hit: MatchGroup): number {
  return container.hasAttribute(FIND_ROW_ATTR) ? 0 : hit.blockText.slice(0, hit.start).split('\n').length - 1
}

/** One row container as we left it: its text and every mark piece in it. */
interface PaintedRows {
  foldedQuery: string
  hits: { line: number; marks: HTMLElement[] }[]
  pieces: readonly HTMLElement[]
  text: string
}

const paintedRows = new WeakMap<Element, PaintedRows>()

/** The container's last paint while it still stands: same query, same text, and exactly the marks
 *  we put there. A render that touched any of them answers null, and the container is repainted. */
function standingPaint(container: Element, foldedQuery: string): null | PaintedRows {
  const paint = paintedRows.get(container)

  if (paint?.foldedQuery !== foldedQuery || container.textContent !== paint.text) {
    return null
  }

  const pieces = markPieces(container)

  return pieces.length === paint.pieces.length && pieces.every((piece, i) => piece === paint.pieces[i]) ? paint : null
}

function paintContainer(container: Element, query: string, foldedQuery: string): PaintedRows {
  const hits = highlightMatches(container, query).map(hit => ({ line: lineOfHit(container, hit), marks: hit.marks }))
  const paint = { foldedQuery, hits, pieces: hits.flatMap(hit => hit.marks), text: container.textContent }

  paintedRows.set(container, paint)

  return paint
}

/** Wrap the mounted rows (never the gutter) that are not already wrapped, and
 *  activate `active` if its row is mounted. Caller holds the `applying` guard. */
function paintRows(element: Element, query: string, active: null | RowMatch, scroll: boolean): void {
  const foldedQuery = foldCase(query)
  const hits: RowHit[] = []
  const seenPerRow = new Map<number, number>()
  const mounted = rowContainers(element).map(container => ({ container, paint: standingPaint(container, foldedQuery) }))

  clearHighlights(element, new Set(mounted.flatMap(({ paint }) => paint?.pieces ?? [])))

  for (const { container, paint } of mounted) {
    const firstRow = Number(container.getAttribute(FIND_ROW_ATTR) ?? container.getAttribute(FIND_ROW_START_ATTR))

    for (const hit of (paint ?? paintContainer(container, query, foldedQuery)).hits) {
      const row = firstRow + hit.line
      const nth = seenPerRow.get(row) ?? 0

      seenPerRow.set(row, nth + 1)
      hits.push({ marks: hit.marks, nth, row })
    }
  }

  const activeHit = active ? hits.find(hit => hit.row === active.row && hit.nth === active.nth) : undefined

  setActiveGroup(activeHit?.marks ?? null, scroll)
}

/** Whether a render inside the scope left something to repair: an unwrapped
 *  occurrence, or (DOM scope) a changed number of hits — matches that only
 *  disappeared still change the count the bar shows. A windowed view's count
 *  comes from its backing rows, which change only by re-registering (the
 *  structure watch handles that). */
function needsRepair(root: Element, query: string): boolean {
  const virtual = findVirtualSourceIn(root)

  return virtual
    ? rowContainers(virtual.element).some(
        container => !standingPaint(container, foldCase(query)) && hasUnmarkedMatch(container, query)
      )
    : hasUnmarkedMatch(root, query) || markGroups(root).length !== lastCount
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

/** A query with nothing to show: drop the active mark. A non-empty query
 *  stays live (watched) so matching content that appears later — a streamed
 *  answer, a switch to a view that has the text — lights up passively; an
 *  empty one stops all maintenance. */
function noMatches(root: Element, query: string): ScopedFindResult {
  setActiveGroup(null)
  activeQuery = query
  lastActiveOrdinal = 0
  ordinalRows = null
  lastCount = 0

  if (query) {
    ensureObserver(root)
  } else {
    stopObserver()
  }

  return DEFAULT_RESULT
}

/**
 * Search the open bar's scope (`currentFindScope`, re-targeting if its root
 * was replaced or hidden). With nothing on screen — a preview mid-reload, no
 * chat surface — the query is still remembered so the structure watch can
 * search the view once it mounts; the result is 0/0 until then.
 */
export function findInCurrentScope(query: string, options: ScopedFindOptions): ScopedFindResult {
  const root = currentFindScope()

  if (root) {
    return performScopedFind(root, query, options)
  }

  activeQuery = query
  lastActiveOrdinal = 0
  ordinalRows = null
  lastCount = 0

  return DEFAULT_RESULT
}

/**
 * Run a scoped find against `root`. When `findNext` is true, advance / step
 * the active match without re-highlighting (the query has not changed). When
 * false, drop prior highlights and re-wrap matches for `query`.
 *
 * Returns the (count, activeOrdinal) the bar should display. Returning a
 * plain object instead of pushing into the store keeps this helper testable
 * without a nanostores harness — the store wires it up.
 */
export function performScopedFind(root: Element, query: string, options: ScopedFindOptions): ScopedFindResult {
  if (!query) {
    clearHighlights(root)

    return noMatches(root, '')
  }

  const virtual = findVirtualSourceIn(root)

  return virtual ? performRowFind(root, virtual, query, options) : performDomFind(root, query, options)
}

function performDomFind(root: Element, query: string, options: ScopedFindOptions): ScopedFindResult {
  const foldedQuery = foldCase(query)
  const existing = markGroups(root)

  // Marks store the ORIGINAL-CASE source slice, so the comparison is
  // case-insensitive — otherwise every Enter/⌘G step on 'Hermes' for 'hermes'
  // re-wraps, loses `data-find-active`, and the ordinal sticks at 1 (#81778).
  // Matching text alone is not enough: a stale mark from an earlier query can
  // match while live occurrences sit unwrapped, so only step when the marks
  // match AND cover every occurrence (review finding on #81778).
  const sameQuery =
    options.findNext &&
    existing.length > 0 &&
    existing.every(marks => foldCase(groupText(marks)) === foldedQuery) &&
    !hasUnmarkedMatch(root, query)

  let groups = existing

  if (!sameQuery) {
    // Mutate under the re-entrancy guard so the re-render watcher doesn't
    // fire on the marks WE are replacing (it has nothing to repair yet).
    applying = true

    try {
      clearHighlights(root)
      groups = highlightMatches(root, query).map(hit => hit.marks)
    } finally {
      applying = false
    }
  }

  if (groups.length === 0) {
    return noMatches(root, query)
  }

  const previousActive = root.querySelector<HTMLElement>(`mark[${ACTIVE_ATTR}]`)
  let nextIndex = 0

  if (previousActive) {
    const previousIndex = groups.findIndex(marks => marks.includes(previousActive))

    if (previousIndex !== -1) {
      nextIndex = options.forward
        ? (previousIndex + 1) % groups.length
        : (previousIndex - 1 + groups.length) % groups.length
    }
  } else if (!options.forward) {
    // Entering find mode backwards (Shift+Enter on first press): land on the
    // last match, matching browser convention.
    nextIndex = groups.length - 1
  }

  setActiveGroup(groups[nextIndex] ?? null)

  // A live search must survive React re-rendering the transcript under us.
  // Remember the query + active position and start watching the scope; the
  // observer re-wraps when a render detaches our marks and re-activates the
  // same ordinal so the user's place doesn't reset to match #1 on the next
  // streamed token.
  activeQuery = query
  lastActiveOrdinal = nextIndex + 1
  ordinalRows = null
  lastCount = groups.length
  ensureObserver(root)

  return { count: groups.length, activeOrdinal: nextIndex + 1 }
}

/** Windowed view: count on the backing rows, reveal the target row, then
 *  highlight what is mounted. The active position is the remembered ordinal
 *  (an unmounted active match has no mark to read it back from). */
function performRowFind(
  root: Element,
  virtual: FoundVirtualSource,
  query: string,
  options: ScopedFindOptions
): ScopedFindResult {
  const { rows } = virtual.source
  const matches = rowMatches(rows, query)

  if (matches.length === 0) {
    applying = true

    try {
      clearHighlights(root)
    } finally {
      applying = false
    }

    return noMatches(root, query)
  }

  // Step from the remembered ordinal only on the rows it was set on: another
  // file / view (a new `rows` reference) starts at the first (or last) match.
  // Scrolling one file keeps the same reference, so its position survives.
  const stepping =
    options.findNext && lastActiveOrdinal > 0 && ordinalRows === rows && foldCase(activeQuery) === foldCase(query)
  const current = Math.min(lastActiveOrdinal, matches.length) - 1

  const nextIndex = stepping
    ? options.forward
      ? (current + 1) % matches.length
      : (current - 1 + matches.length) % matches.length
    : options.forward
      ? 0
      : matches.length - 1

  const match = matches[nextIndex]!

  applying = true

  try {
    virtual.source.revealRow(match.row)
    paintRows(virtual.element, query, match, true)
  } finally {
    applying = false
  }

  activeQuery = query
  lastActiveOrdinal = nextIndex + 1
  ordinalRows = rows
  lastCount = matches.length
  ensureObserver(root)

  return { count: matches.length, activeOrdinal: nextIndex + 1 }
}

// ── Re-apply on React re-render ─────────────────────────────────────────────
/**
 * Attach the scope watcher, if it isn't already attached. Only observes the
 * current scope; a fresh `captureFindScope` (or close) detaches it.
 */
function ensureObserver(root: Element): void {
  if (observer && observedRoot === root) {
    return
  }

  stopObserver()
  observer = new MutationObserver(() => scheduleReapply())
  observer.observe(root, { childList: true, subtree: true })
  observedRoot = root
}

function stopObserver(): void {
  observer?.disconnect()
  observer = null
  observedRoot = null
}

/**
 * Coalesce a mutation burst (one streaming delta, one window scroll) into a
 * single re-apply that runs on the next microtask. A no-op when the marks
 * still cover the query — React reusing an untouched region doesn't need any
 * work.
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

    if (applying || !scopeRoot?.isConnected || !activeQuery) {
      return
    }

    // Nothing to repair: every occurrence is still wrapped and the count is
    // unchanged (React only touched a region that doesn't match the query).
    if (!needsRepair(scopeRoot, activeQuery)) {
      return
    }

    reapplying(scopeRoot)
  })
}

/**
 * Re-wrap every occurrence in the scope after React detached our previous
 * marks (or the view changed under the open bar), re-activating the position
 * the user was on, and publish the new count / ordinal. Passive: never
 * scrolls — the reader is driving the viewport. Runs with `applying` set so
 * the observer ignores the mutations WE make, then drains any `pending`
 * mutation that arrived during the apply.
 */
function reapplying(root: HTMLElement): void {
  const virtual = findVirtualSourceIn(root)
  let result: ScopedFindResult

  applying = true

  try {
    if (virtual) {
      // The window moved (user scroll) or a chunk re-highlighted: re-wrap the
      // mounted rows. New backing rows (reload, view / tab switch) carry no
      // position over — nothing is active until the next step.
      const { rows } = virtual.source
      const matches = rowMatches(rows, activeQuery)
      const ordinal = ordinalRows === rows ? Math.min(lastActiveOrdinal, matches.length) : 0

      paintRows(virtual.element, activeQuery, matches[ordinal - 1] ?? null, false)
      ordinalRows = rows
      result = { count: matches.length, activeOrdinal: ordinal }
    } else {
      clearHighlights(root)
      const groups = highlightMatches(root, activeQuery)
      // Re-activate the same ordinal the user last stood on, clamped to the
      // re-wrapped set, so a mid-stream re-render doesn't bounce their place
      // back to match #1.
      const ordinal = Math.min(lastActiveOrdinal, groups.length)

      setActiveGroup(groups[ordinal - 1]?.marks ?? null, false)
      ordinalRows = null
      result = { count: groups.length, activeOrdinal: ordinal }
    }
  } finally {
    applying = false
  }

  lastActiveOrdinal = result.activeOrdinal
  lastCount = result.count
  ensureObserver(root)
  listener?.onResult(result)

  if (pending) {
    pending = false
    scheduleReapply()
  }
}

// ── Structure watch (open bar only) ────────────────────────────────────────
// The in-scope observer cannot see its own root being replaced (a reload shows
// the loader, a view switch mounts a new root) or hidden (tab switch). This
// watcher picks those up — plus new windowed rows registering — and re-targets /
// re-paints passively. While the root is on screen only its own ancestors can
// unmount or hide it, so only they are watched and a chat streaming beside the
// preview costs nothing. Once it is gone or hidden its replacement can appear
// anywhere, so the whole document is watched until one does. Mutations INSIDE
// the scope are the re-render watcher's job.
const PANE_HIDDEN_ATTR = 'data-pane-hidden'
const ANY_SCOPE_SELECTOR = `${SCOPE_SELECTOR}, ${PREVIEW_SCOPE_SELECTOR}`

let structureObserver: MutationObserver | null = null
let stopSourceWatch: (() => void) | null = null
let structureScheduled = false
/** The on-screen root's ancestors under watch, or null while watching the document. */
let watchedAncestors: null | readonly Element[] = null

function ancestorsOf(element: Element): Element[] {
  const ancestors: Element[] = []

  for (let node = element.parentElement; node; node = node.parentElement) {
    ancestors.push(node)
  }

  return ancestors
}

const isOnScreen = (root: HTMLElement | null): root is HTMLElement =>
  Boolean(root?.isConnected && !isElementInHiddenPane(root))

/** Point the structure watcher at what can change the scope from here. */
function watchStructure(): void {
  watchedAncestors = null
  structureObserver?.disconnect()

  if (!structureObserver || !scopeRoot) {
    // Nothing was captured, so there is nothing to re-target.
    return
  }

  const hiddenFlips = { attributeFilter: [PANE_HIDDEN_ATTR], attributes: true }

  if (!isOnScreen(scopeRoot)) {
    structureObserver.observe(document.body, { ...hiddenFlips, childList: true, subtree: true })

    return
  }

  watchedAncestors = ancestorsOf(scopeRoot)
  structureObserver.observe(scopeRoot, hiddenFlips)

  for (const ancestor of watchedAncestors) {
    structureObserver.observe(ancestor, { ...hiddenFlips, childList: true })
  }
}

function startStructureWatch(): void {
  stopStructureWatch()

  if (typeof MutationObserver === 'undefined' || !document.body) {
    return
  }

  structureObserver = new MutationObserver(records => {
    if (watchedAncestors && isOnScreen(scopeRoot)) {
      // Still on screen: a sibling came or went, or the pane moved to other ancestors.
      const ancestors = ancestorsOf(scopeRoot)

      if (ancestors.length !== watchedAncestors.length || ancestors.some((node, i) => node !== watchedAncestors?.[i])) {
        watchStructure()
      }
    } else if (watchedAncestors || records.some(mayRestoreScope)) {
      scheduleStructureRefresh()
    }
  })
  watchStructure()
  stopSourceWatch = onFindVirtualSourceChange(scheduleStructureRefresh)
}

function stopStructureWatch(): void {
  structureObserver?.disconnect()
  structureObserver = null
  watchedAncestors = null
  stopSourceWatch?.()
  stopSourceWatch = null
  structureScheduled = false
}

const holdsScope = (node: Node): boolean =>
  node instanceof Element && (node.matches(ANY_SCOPE_SELECTOR) || node.querySelector(ANY_SCOPE_SELECTOR) !== null)

/** While the root is off screen: could this put it, or its replacement, back? */
function mayRestoreScope(record: MutationRecord): boolean {
  if (record.type === 'attributes' || !scopeRoot?.isConnected) {
    return true
  }

  if (scopeRoot.contains(record.target)) {
    return false
  }

  return [...record.addedNodes].some(holdsScope) || [...record.removedNodes].some(holdsScope)
}

function scheduleStructureRefresh(): void {
  if (structureScheduled || !scopeAnchor) {
    return
  }

  structureScheduled = true

  queueMicrotask(() => {
    structureScheduled = false
    refreshPassively()
  })
}

/** Re-resolve the scope and, while a query is live, re-paint and publish. */
function refreshPassively(): void {
  if (applying || !scopeAnchor) {
    return
  }

  const root = currentFindScope()

  watchStructure()

  if (!root) {
    // The view is gone (a preview showing its loader): 0/0 until it mounts.
    stopObserver()

    if (activeQuery && lastCount > 0) {
      lastCount = 0
      listener?.onResult(DEFAULT_RESULT)
    }

    return
  }

  if (activeQuery) {
    reapplying(root)
  }
}

/** Tear down highlights and the scope marker — called when the bar closes. */
export function releaseFindScope(): void {
  const roots = document.querySelectorAll<HTMLElement>(`[${ROOT_ATTR}]`)

  for (const root of roots) {
    clearHighlights(root)
    root.removeAttribute(ROOT_ATTR)
  }

  setActiveGroup(null)
  resetScopeState()
}
