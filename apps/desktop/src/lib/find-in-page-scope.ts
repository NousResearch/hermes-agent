/**
 * Renderer-side find highlighting scoped to the current chat or file preview.
 *
 * The search reads a DOM snapshot and paints through the CSS Custom Highlight
 * API. Unlike element wrapping, Ranges do not split React-owned text nodes,
 * disturb a live caret, or cause MutationObserver to see the highlight paint as
 * a new document revision. A passive observer rescans changed subtrees, never
 * edits them, and remains live for a non-empty query even when the initial
 * count is zero (a streamed answer can supply the first match).
 *
 * Scope selection is fixed at open time: chat or a preview in one layout zone.
 * Structure changes may retarget within that kind, never silently to another
 * view. Windowed previews count their full backing rows before revealing and
 * painting the hit in the mounted window. #81726, #174650, #175897 retained.
 */

import { scrollForReader } from '@/components/assistant-ui/thread/use-thread-resize-pin'
import { queryAllVisible, queryVisible } from '@/components/pane-shell/pane-visibility'

import { FIND_ROW_ATTR, FIND_ROW_START_ATTR, findOccurrences, foldCase } from './find-text-match'
import { findVirtualSourceIn, type FoundVirtualSource, onFindVirtualSourceChange } from './find-virtual-source'

export const FIND_HIGHLIGHT = 'hermes-find'
export const ACTIVE_FIND_HIGHLIGHT = 'hermes-find-active'

const SCOPE_SELECTOR = '[data-chat-surface]'
const PREVIEW_SCOPE_SELECTOR = '[data-find-scope="preview"]'
const TREE_GROUP_ATTR = 'data-tree-group'
const ROOT_ATTR = 'data-find-root'
const ROW_CONTAINER_SELECTOR = `[${FIND_ROW_ATTR}], [${FIND_ROW_START_ATTR}]`
const SKIPPED_SELECTOR =
  'script, style, noscript, [role="search"], textarea, [contenteditable]:not([contenteditable="false"]), [role="textbox"]'
const INLINE_TAGS = new Set(
  'A ABBR B BDI BDO CITE CODE DATA DEL DFN EM FONT I INS KBD LABEL MARK Q S SAMP SMALL SPAN STRONG SUB SUP TIME U VAR'.split(
    ' '
  )
)
const BLOCK_BOUNDARY_SELECTOR = `[${FIND_ROW_ATTR}], .block, .flex, .grid`

type HighlightRange = { blockText: string; end: number; key?: string; range: Range; start: number }
type Match = { blockText: string; end: number; key: string; pieces: HighlightRange[]; start: number }

/** One seekable text region. Text crossing styled spans stays one phrase; visual
 * blocks are independent so a match cannot join separate lines, cells or rows. */
interface TextBlock {
  elements: Element[]
  pieces: (Text | null)[]
  text: string
}

let observer: null | MutationObserver = null
let observedRoot: null | Element = null
let scopeRoot: null | HTMLElement = null
let activeQuery = ''
let lastCount = 0
let lastActiveOrdinal = 0
let ordinalRows: null | readonly string[] = null
let applying = false
let scheduled = false
let dirtyRoots = new Set<Element>()
let scanCache: null | { query: string; ranges: (HighlightRange | Match)[] } = null
let rangeSources = new Map<Range, Node>()
let publishedQuery = ''

type ScopeAnchor = { kind: 'chat' } | { groupId: null | string; kind: 'preview' }
let scopeAnchor: null | ScopeAnchor = null

export interface FindScopeListener {
  onResult: (result: ScopedFindResult) => void
  onRetarget?: (root: HTMLElement) => void
}
let listener: null | FindScopeListener = null

export interface FindScopeHint {
  activeGroupId?: null | string
}
export interface ScopedFindResult {
  count: number
  activeOrdinal: number
}
export interface ScopedFindOptions {
  forward: boolean
  findNext: boolean
}
export interface RecapturedFindScope {
  result: ScopedFindResult
  root: null | HTMLElement
}

const DEFAULT_RESULT: ScopedFindResult = { count: 0, activeOrdinal: 0 }

/** Production installs one Highlight per named registry entry. Test doubles
 * accept the same iterable/size/add/delete shape, with real Map replacement
 * semantics. Do not reuse an old Highlight across registrations: old ranges
 * stay valid and could otherwise paint over the next match set. */
type PaintHighlight = {
  add(range: Range): unknown
  delete(range: Range): boolean
  has(range: Range): boolean
  ranges(): Range[]
  size: number
}
let testRegistry: null | Map<string, PaintHighlight> = null
function registry(): null | HighlightRegistry {
  const native = globalThis.CSS?.highlights as HighlightRegistry | undefined
  if (native) return native
  if (typeof document === 'undefined' || typeof Range !== 'function') return null
  if (!testRegistry) testRegistry = new Map()
  const set = testRegistry
  return set as unknown as HighlightRegistry
}
function newHighlight(): Highlight {
  return new Highlight()
}

function clearRegistered() {
  const css = registry()
  css?.delete(FIND_HIGHLIGHT)
  css?.delete(ACTIVE_FIND_HIGHLIGHT)
  for (const range of rangeSources.keys()) {
    try {
      range.detach()
    } catch {
      /* detached Range */
    }
  }
  rangeSources = new Map()
  scanCache = null
  publishedQuery = ''
}
function registerRanges(query: string, ranges: readonly HighlightRange[], active: readonly HighlightRange[] | null) {
  clearRegistered()
  if (!query || ranges.length === 0) return
  const format = registry()
  if (!format) {
    const count = new Set(ranges.map(hit => hit.key)).size
    scanCache = { query, ranges: [...new Map(ranges.map(hit => [hit.key, hit])).values()] }
    lastCount = count
    return
  }
  const count = new Set(ranges.map(hit => hit.key)).size
  const all = newHighlight()
  const current = newHighlight()
  for (const hit of ranges) all.add(hit.range)
  if (active) for (const hit of active) current.add(hit.range)
  format.set(FIND_HIGHLIGHT, all)
  format.set(ACTIVE_FIND_HIGHLIGHT, current)
  rangeSources = new Map(ranges.map(hit => [hit.range, hit.range.startContainer]))
  scanCache = { query, ranges: [...new Map(ranges.map(hit => [hit.key, hit])).values()] }
  // Without a highlight registry (e.g. unsupported browser), leave the prior
  // scan cache alone: case-only stepping still works without constructing a fake Highlight.
  publishedQuery = query
  lastCount = count
}

function isInline(el: Element): boolean {
  return INLINE_TAGS.has(el.tagName) && !el.matches(BLOCK_BOUNDARY_SELECTOR)
}

function collectBlocks(root: Element, excluded?: ReadonlySet<Node>): TextBlock[] {
  const blocks: TextBlock[] = []
  let block: TextBlock = { elements: [], pieces: [], text: '' }
  const flush = () => {
    if (block.pieces.length > 0) blocks.push(block)
    block = { elements: [], pieces: [], text: '' }
  }
  const visit = (node: Node) => {
    for (let child = node.firstChild; child; child = child.nextSibling) {
      if (child.nodeType === Node.TEXT_NODE) {
        const text = child.nodeValue ?? ''
        if (text) {
          block.pieces.push(child as Text)
          block.text += text
        }
      } else if (child.nodeType === Node.ELEMENT_NODE) {
        const el = child as Element
        if (excluded?.has(el) || el.matches(SKIPPED_SELECTOR)) {
          flush()
          continue
        }
        if (isInline(el)) {
          block.elements.push(el)
          visit(el)
        } else {
          flush()
          visit(el)
          flush()
        }
      }
    }
  }
  if (root.nodeType === Node.ELEMENT_NODE && (root as Element).matches(SKIPPED_SELECTOR)) return blocks
  if (root.nodeType === Node.ELEMENT_NODE) block.elements.push(root as Element)
  visit(root)
  flush()
  return blocks
}

function collectMatches(root: Element, query: string, excluded?: ReadonlySet<Node>): Match[] {
  const folded = foldCase(query)
  if (!folded) return []
  const matches: Match[] = []
  const blocks = collectBlocks(root, excluded)
  for (const [blockStart, block] of blocks.entries()) {
    const starts = findOccurrences(block.text, folded)
    if (!starts.length) continue
    let s = 0
    for (const start of starts) {
      const end = start + folded.length
      let first = s
      while (first < block.pieces.length && offsetOf(block, first) + (block.pieces[first]?.length ?? 0) <= start)
        first++
      const matched: HighlightRange[] = []
      for (let i = first; i < block.pieces.length; i++) {
        const node = block.pieces[i]!
        const base = offsetOf(block, i)
        if (base >= end) break
        const range = node.ownerDocument.createRange()
        range.setStart(node, Math.max(0, start - base))
        range.setEnd(node, Math.min(node.length, end - base))
        matched.push({ blockText: block.text, end, key: `${blockStart}:${start}:${end}`, range, start })
      }
      matches.push({
        blockText: block.text,
        end,
        key: matched[0]?.key ?? `${blockStart}:${start}:${end}`,
        pieces: matched,
        start
      })
      s = first
    }
  }
  return matches
}
function offsetOf(block: TextBlock, i: number): number {
  let base = 0
  for (let j = 0; j < i; j++) base += block.pieces[j]?.length ?? 0
  return base
}

/** A logical hit can have several inline text pieces. */

function visibleInZone(groupId: null | string): null | HTMLElement {
  return (
    queryAllVisible<HTMLElement>(PREVIEW_SCOPE_SELECTOR).find(
      root =>
        groupId === null || (root.closest(`[${TREE_GROUP_ATTR}]`)?.getAttribute(TREE_GROUP_ATTR) ?? null) === groupId
    ) ?? null
  )
}
function focusedPreview(hint: FindScopeHint): null | HTMLElement {
  const focused = document.activeElement
  if (focused && focused !== document.body && !focused.closest('[role="search"]')) {
    const preview = focused.closest<HTMLElement>(PREVIEW_SCOPE_SELECTOR)
    if (preview && !preview.closest('[data-pane-hidden]')) return preview
    if (focused.closest(SCOPE_SELECTOR)) return null
  }
  return hint.activeGroupId ? visibleInZone(hint.activeGroupId) : null
}
export function resolveCurrentFindScope(hint: FindScopeHint = {}): null | HTMLElement {
  return focusedPreview(hint) ?? queryVisible<HTMLElement>(SCOPE_SELECTOR)
}
export function captureFindScope(
  hint: FindScopeHint = {},
  scopeListener: FindScopeListener | null = null
): null | HTMLElement {
  const root = resolveCurrentFindScope(hint)
  adoptScope(root, scopeListener)
  return root
}
function adoptScope(root: null | HTMLElement, scopeListener: null | FindScopeListener) {
  root?.setAttribute(ROOT_ATTR, '')
  resetScopeState()
  scopeRoot = root
  scopeAnchor = root?.matches(PREVIEW_SCOPE_SELECTOR)
    ? { groupId: root.closest(`[${TREE_GROUP_ATTR}]`)?.getAttribute(TREE_GROUP_ATTR) ?? null, kind: 'preview' }
    : { kind: 'chat' }
  listener = scopeListener
  startStructureWatch()
}
export function recaptureFindScope(hint: FindScopeHint, query: string): null | RecapturedFindScope {
  if (!scopeAnchor) return null
  const next = resolveCurrentFindScope(hint)
  if (next === currentFindScope()) return null
  const previous = listener
  releaseFindScope()
  adoptScope(next, previous)
  return { result: findInCurrentScope(query, { forward: true, findNext: false }), root: next }
}
function resetScopeState() {
  stopObserver()
  stopStructureWatch()
  scopeRoot = null
  scopeAnchor = null
  listener = null
  activeQuery = ''
  lastCount = 0
  lastActiveOrdinal = 0
  ordinalRows = null
  applying = false
  scheduled = false
  dirtyRoots.clear()
  clearRegistered()
}
export function currentFindScope(): null | HTMLElement {
  const roots = [...document.querySelectorAll<HTMLElement>(`[${ROOT_ATTR}]`)]
  for (const root of roots) if (!root.closest('[data-pane-hidden]')) return root
  if (roots.length === 0 && (!scopeRoot || scopeRoot.isConnected)) return null
  return retarget(roots)
}
function retarget(roots: readonly HTMLElement[]): null | HTMLElement {
  const foreground =
    scopeAnchor?.kind === 'preview' ? visibleInZone(scopeAnchor.groupId) : queryVisible<HTMLElement>(SCOPE_SELECTOR)
  if (!foreground) return null
  for (const root of roots) if (root !== foreground) root.removeAttribute(ROOT_ATTR)
  stopObserver()
  scopeRoot = foreground
  foreground.setAttribute(ROOT_ATTR, '')
  clearPaint()
  watchStructure()
  listener?.onRetarget?.(foreground)
  return foreground
}

function clearPaint() {
  clearRegistered()
}
function scrollActive(hit: HighlightRange) {
  const element = hit.range.startContainer.parentElement
  if (typeof element?.scrollIntoView !== 'function') return
  scrollForReader(element, inTranscript =>
    element.scrollIntoView({ block: inTranscript ? 'center' : 'nearest', inline: 'nearest' })
  )
}

interface RowMatch {
  nth: number
  row: number
}
let lastRowScan: null | { foldedQuery: string; matches: readonly RowMatch[]; rows: readonly string[] } = null
function rowMatches(rows: readonly string[], query: string): readonly RowMatch[] {
  const foldedQuery = foldCase(query)
  if (lastRowScan?.rows === rows && lastRowScan.foldedQuery === foldedQuery) return lastRowScan.matches
  const matches: RowMatch[] = []
  rows.forEach((text, row) => findOccurrences(text, foldedQuery).forEach((_start, nth) => matches.push({ nth, row })))
  lastRowScan = { foldedQuery, matches, rows }
  return matches
}
function rowContainers(element: Element): HTMLElement[] {
  return [...element.querySelectorAll<HTMLElement>(ROW_CONTAINER_SELECTOR)]
}

/** Search only mounted rows; do not wrap the gutter or change any DOM node. */
function paintRows(element: Element, query: string): { activeKey: string | null; hits: HighlightRange[] } {
  const hits: HighlightRange[] = []
  const seen = new Map<number, number>()
  let activeKey: string | null = null
  for (const box of rowContainers(element)) {
    const firstRow = Number(box.getAttribute(FIND_ROW_ATTR) ?? box.getAttribute(FIND_ROW_START_ATTR))
    for (const hit of collectMatches(box, query)) {
      const row = firstRow + hit.blockText.slice(0, hit.start).split('\n').length - 1
      const nth = seen.get(row) ?? 0
      seen.set(row, nth + 1)
      const key = `${row}:${nth}`
      activeKey ??= null
      for (const piece of hit.pieces) hits.push({ ...piece, key })
    }
  }
  return { activeKey, hits }
}

export function performScopedFind(root: Element, query: string, options: ScopedFindOptions): ScopedFindResult {
  const virtual = findVirtualSourceIn(root)
  if (!query) {
    clearPaint()
    return noMatches(root, '')
  }
  const result = virtual ? performRowFind(root, virtual, query, options) : performDomFind(root, query, options)
  activeQuery = query
  return result
}
export function findInCurrentScope(query: string, options: ScopedFindOptions): ScopedFindResult {
  const root = currentFindScope()
  if (root) return performScopedFind(root, query, options)
  activeQuery = query
  lastCount = 0
  lastActiveOrdinal = 0
  ordinalRows = null
  return DEFAULT_RESULT
}
function noMatches(root: Element, query: string): ScopedFindResult {
  lastActiveOrdinal = 0
  ordinalRows = null
  lastCount = 0
  activeQuery = query
  if (query) ensureObserver(root)
  else {
    stopObserver()
    clearPaint()
  }
  return DEFAULT_RESULT
}

function performDomFind(root: Element, query: string, options: ScopedFindOptions): ScopedFindResult {
  const hits = collectMatches(root, query)
  if (!hits.length) return noMatches(root, query)
  const same =
    options.findNext &&
    publishedQuery === query &&
    scanCache?.query === query &&
    lastCount === hits.length &&
    lastActiveOrdinal > 0
  const index = options.findNext
    ? same
      ? (lastActiveOrdinal - 1 + (options.forward ? 1 : -1) + hits.length) % hits.length
      : options.forward
        ? 0
        : hits.length - 1
    : options.forward
      ? 0
      : hits.length - 1
  const hit = hits[index]!
  const ranges = hits.flatMap(match => match.pieces)
  registerRanges(query, ranges, hit.pieces)
  scrollActive(hit.pieces[0]!)
  lastActiveOrdinal = index + 1
  ordinalRows = null
  ensureObserver(root)
  return { count: hits.length, activeOrdinal: index + 1 }
}

function performRowFind(
  root: Element,
  virtual: FoundVirtualSource,
  query: string,
  options: ScopedFindOptions
): ScopedFindResult {
  const { rows } = virtual.source
  const matches = rowMatches(rows, query)
  if (!matches.length) {
    clearPaint()
    return noMatches(root, query)
  }
  const stepping =
    options.findNext && lastActiveOrdinal > 0 && ordinalRows === rows && foldCase(activeQuery) === foldCase(query)
  const current = Math.min(lastActiveOrdinal, matches.length) - 1
  const index = stepping
    ? (current + (options.forward ? 1 : -1) + matches.length) % matches.length
    : options.forward
      ? 0
      : matches.length - 1
  const match = matches[index]!
  applying = true
  try {
    virtual.source.revealRow(match.row)
    const painted = paintRows(virtual.element, query).hits
    const wanted = painted.filter(h => h.key === `${match.row}:${match.nth}`)
    registerRanges(query, painted, wanted)
  } finally {
    applying = false
  }
  lastActiveOrdinal = index + 1
  ordinalRows = rows
  activeQuery = query
  lastCount = matches.length
  ensureObserver(root)
  return { count: matches.length, activeOrdinal: index + 1 }
}

function ensureObserver(root: Element) {
  if (root !== scopeRoot) return
  if (observer && observedRoot === root) return
  stopObserver()
  observer = new MutationObserver(records => {
    onChange(root, records)
  })
  observer.observe(root, { childList: true, subtree: true, characterData: true })
  observedRoot = root
}
function stopObserver() {
  observer?.disconnect()
  observer = null
  observedRoot = null
  dirtyRoots.clear()
}

function onChange(root: Element, records: readonly MutationRecord[]) {
  if (applying || !activeQuery || root !== scopeRoot) return
  // Only the mutation notification is used to schedule work; the range
  // highlights themselves cannot retrigger this observer.
  if (records.length === 0) {
    scheduleReapply(root)
    return
  }
  for (const record of records) {
    let target = record.target
    if (target.nodeType !== Node.ELEMENT_NODE) target = target.parentNode ?? root
    dirtyRoots.add(target as Element)
  }
  // A streamed answer with no initial hits is still watched; zero is a live result.
  scheduleReapply(root)
}
function scheduleReapply(root: Element) {
  if (scheduled) return
  scheduled = true
  queueMicrotask(() => {
    scheduled = false
    if (applying || !activeQuery || root !== scopeRoot || !root.isConnected) return
    reapplying(root, true)
  })
}

function reapplying(root: Element, passive: boolean) {
  const virtual = findVirtualSourceIn(root)
  applying = true
  let result: ScopedFindResult
  try {
    if (virtual) {
      const { rows } = virtual.source
      const matches = rowMatches(rows, activeQuery)
      const ordinal = ordinalRows === rows && lastActiveOrdinal > 0 ? Math.min(lastActiveOrdinal, matches.length) : 0
      const painted = paintRows(virtual.element, activeQuery).hits
      const match = matches[ordinal - 1]
      const wanted = match ? painted.filter(h => h.key === `${match.row}:${match.nth}`) : []
      registerRanges(activeQuery, painted, wanted)
      ensureObserver(root)
      result = { count: matches.length, activeOrdinal: ordinal }
      ordinalRows = rows
    } else {
      const hits = collectMatches(root, activeQuery)
      // Position survives passive renders and view retargets, but a pointer
      // into one prior DOM node does not. Do not scroll on background repaint.
      const ordinal = hits.length && lastActiveOrdinal > 0 ? Math.min(lastActiveOrdinal, hits.length) : 0
      const hit = ordinal ? hits[ordinal - 1]! : null
      registerRanges(
        activeQuery,
        hits.flatMap(match => match.pieces),
        hit?.pieces ?? null
      )
      ensureObserver(root)
      result = { count: hits.length, activeOrdinal: ordinal }
      ordinalRows = null
    }
  } finally {
    applying = false
  }
  lastActiveOrdinal = result.activeOrdinal
  lastCount = result.count
  if (passive) {
    dirtyRoots.clear()
    listener?.onResult(result)
  }
}

// ── Structure watch (scope can move, unload or mount) ──────────────────────
let structureObserver: MutationObserver | null = null
let removeSourceListener: null | (() => void) = null
let structureScheduled = false
let watchedAncestors: null | readonly Element[] = null
function ancestors(element: Element): Element[] {
  const list: Element[] = []
  for (let parent = element.parentElement; parent; parent = parent.parentElement) list.push(parent)
  return list
}
const onScreen = (root: null | HTMLElement): root is HTMLElement =>
  Boolean(root?.isConnected && !root.closest('[data-pane-hidden]'))
function watchStructure() {
  watchedAncestors = null
  structureObserver?.disconnect()
  if (!structureObserver || !scopeRoot) return
  const flags: MutationObserverInit = {
    attributeFilter: ['data-pane-hidden'],
    attributes: true,
    childList: true,
    subtree: true
  }
  if (!onScreen(scopeRoot)) {
    structureObserver.observe(document.body, flags)
    return
  }
  watchedAncestors = ancestors(scopeRoot)
  structureObserver.observe(scopeRoot, { attributeFilter: ['data-pane-hidden'], attributes: true })
  for (const el of watchedAncestors) structureObserver.observe(el, flags)
}
function startStructureWatch() {
  stopStructureWatch()
  if (typeof MutationObserver === 'undefined' || !document.body) return
  structureObserver = new MutationObserver(() => {
    if (watchedAncestors && onScreen(scopeRoot)) {
      const next = ancestors(scopeRoot)
      if (next.length !== watchedAncestors.length || next.some((el, i) => el !== watchedAncestors![i])) watchStructure()
    } else scheduleStructure()
  })
  watchStructure()
  removeSourceListener = onFindVirtualSourceChange(scheduleStructure)
}
function stopStructureWatch() {
  structureObserver?.disconnect()
  structureObserver = null
  watchedAncestors = null
  removeSourceListener?.()
  removeSourceListener = null
  structureScheduled = false
}
function scheduleStructure() {
  if (structureScheduled || !scopeAnchor) return
  structureScheduled = true
  queueMicrotask(() => {
    structureScheduled = false
    refreshPassively()
  })
}
function refreshPassively() {
  if (applying || !scopeAnchor) return
  const root = currentFindScope()
  watchStructure()
  if (!root) {
    stopObserver()
    if (activeQuery && lastCount > 0) {
      lastCount = 0
      listener?.onResult(DEFAULT_RESULT)
    }
    return
  }
  if (activeQuery) reapplying(root, true)
}

export function releaseFindScope(): void {
  for (const root of document.querySelectorAll<HTMLElement>(`[${ROOT_ATTR}]`)) root.removeAttribute(ROOT_ATTR)
  resetScopeState()
}
