/**
 * Selection anchors for local documents shown in the preview rail.
 *
 * A revision request about "this sentence", "these cells" or "that chart" must
 * point at one object in one exact version of the file. An anchor therefore
 * carries three things and nothing more:
 *
 * - the SHA-256 of the file bytes the preview rendered (`fingerprint`),
 * - a location built from the renderer's `data-anchor` ids (paragraph or table
 *   plus character offsets, a sheet range, a slide shape, a PDF page), with
 *   the excerpt's occurrence number so the second of two identical sentences
 *   never resolves to the first,
 * - a bounded excerpt, so the composer quotes the selection, never the file.
 *
 * Before a request is sent the bytes are read again (`revalidateDocumentAnchors`);
 * a file that changed on disk is refused and must be re-anchored rather than
 * edited at a guessed position. PDFs are read-only here: their anchors ask for
 * an annotation unless the caller explicitly asks for an edit.
 *
 * The module is DOM-only (no React, no store) so the composer, tests and any
 * later surface share one implementation.
 */

import { DOCUMENT_PREVIEW_CLASS } from './document-preview'

/** Longest excerpt an anchor carries into the composer. */
export const DOCUMENT_EXCERPT_MAX_CHARS = 600

export interface DocumentFingerprint {
  byteSize: number
  /** Lowercase hex SHA-256 of the exact file bytes the preview rendered. */
  sha256: string
}

/** Shape kinds the renderer marks with `data-shape-kind`; plain text shapes have none. */
export type DocumentShapeKind = 'chart' | 'table' | 'text'

export type DocumentAnchorLocation =
  /** A Word paragraph (`p<N>`, plus Word's `w14:paraId` when present) or table (`t<N>`). */
  | { anchorId: string; end: number; kind: 'block'; paraId?: string; start: number }
  /** A rectangular cell range on one worksheet (`sheet<N>`). */
  | { anchorId: string; kind: 'range'; range: string; sheetName: string }
  /** A shape on a slide (`slide<N>` in deck order) — charts and tables included. */
  | {
      anchorId: string
      end?: number
      kind: 'shape'
      shapeId: string
      shapeKind: DocumentShapeKind
      slidePart: string
      start?: number
    }
  /** A page of a PDF (1-based); the native viewer exposes no finer DOM. */
  | { kind: 'pdf-page'; page: number }

type ShapeLocation = Extract<DocumentAnchorLocation, { kind: 'shape' }>

export type DocumentAnchorIntent = 'annotate' | 'edit'

export interface DocumentSelectionAnchor {
  /** 1-based occurrence of the excerpt's text in the whole rendered document. */
  occurrence: { index: number; total: number }
  excerpt: string
  /** Full length of the selected text; `excerpt` may be a bounded prefix of it. */
  excerptLength: number
  fingerprint: DocumentFingerprint
  intent: DocumentAnchorIntent
  location: DocumentAnchorLocation
  path: string
  /**
   * Who located the selection. Absent = captured from the rendered document.
   * `user-provided` = the user typed the page and quote (the native PDF viewer
   * reports neither), so nothing about them was checked against the file text.
   */
  provenance?: 'user-provided'
  version: 1
}

/** Identity of the rendered document, read from the preview root's attributes. */
export interface DocumentPreviewSource {
  fingerprint: DocumentFingerprint
  path: string
}

const SOURCE_PATH_ATTR = 'data-document-path'
const SOURCE_SHA_ATTR = 'data-document-sha256'
const SOURCE_SIZE_ATTR = 'data-document-bytes'

/** Attributes the preview root carries so a selection can find its source. */
export function documentPreviewSourceAttributes(source: DocumentPreviewSource): Record<string, string> {
  return {
    [SOURCE_PATH_ATTR]: source.path,
    [SOURCE_SHA_ATTR]: source.fingerprint.sha256,
    [SOURCE_SIZE_ATTR]: String(source.fingerprint.byteSize)
  }
}

export function readDocumentPreviewSource(root: Element): DocumentPreviewSource | null {
  const path = root.getAttribute(SOURCE_PATH_ATTR)
  const sha256 = root.getAttribute(SOURCE_SHA_ATTR)
  const byteSize = Number(root.getAttribute(SOURCE_SIZE_ATTR))

  if (!path || !sha256 || !/^[0-9a-f]{64}$/.test(sha256) || !Number.isInteger(byteSize) || byteSize < 0) {
    return null
  }

  return { fingerprint: { byteSize, sha256 }, path }
}

// ---------------------------------------------------------------------------
// Fingerprints
// ---------------------------------------------------------------------------

export async function fingerprintDocumentBytes(bytes: Uint8Array): Promise<DocumentFingerprint> {
  // `slice()` hands subtle a plain ArrayBuffer-backed view (never a shared buffer).
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes.slice())
  const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('')

  return { byteSize: bytes.byteLength, sha256 }
}

export function sameDocumentFingerprint(a: DocumentFingerprint, b: DocumentFingerprint): boolean {
  return a.sha256 === b.sha256 && a.byteSize === b.byteSize
}

/** Bytes of a base64 `data:` URL (what the desktop file bridge returns). */
export function dataUrlBytes(dataUrl: string): Uint8Array {
  const comma = dataUrl.indexOf(',')

  if (!dataUrl.startsWith('data:') || comma < 0 || !dataUrl.slice(0, comma).includes(';base64')) {
    throw new Error('expected a base64 data: URL')
  }

  const binary = atob(dataUrl.slice(comma + 1))

  return Uint8Array.from(binary, char => char.charCodeAt(0))
}

// ---------------------------------------------------------------------------
// Excerpts and occurrences
// ---------------------------------------------------------------------------

/** Collapsed whitespace, clipped to `max` characters with an ellipsis. */
export function boundDocumentExcerpt(text: string, max = DOCUMENT_EXCERPT_MAX_CHARS): string {
  const flat = text.replace(/\s+/g, ' ').trim()

  return flat.length > max ? clippedExcerpt(flat, max) : flat
}

function clippedExcerpt(text: string, max: number): string {
  let end = Math.max(0, max - 1)
  const last = text.charCodeAt(end - 1)

  // Leave room for the ellipsis without splitting a UTF-16 surrogate pair.
  if (last >= 0xd800 && last <= 0xdbff) {
    end -= 1
  }
  return `${text.slice(0, end).trimEnd()}…`
}

function countOccurrences(haystack: string, needle: string, before: number): { index: number; total: number } {
  if (!needle) {
    return { index: 1, total: 1 }
  }

  let index = 0
  let total = 0

  for (let at = haystack.indexOf(needle); at >= 0; at = haystack.indexOf(needle, at + 1)) {
    total += 1

    if (at <= before) {
      index = total
    }
  }

  return { index: Math.max(index, 1), total: Math.max(total, 1) }
}

/** Character offset of (node, offset) inside `container`'s text. */
function textOffsetWithin(container: Node, node: Node, offset: number): number {
  const range = container.ownerDocument!.createRange()

  range.selectNodeContents(container)
  range.setEnd(node, offset)

  return range.toString().length
}

// ---------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------

const BLOCK_SELECTOR = '[data-anchor^="p"], [data-anchor^="t"]'

function elementOf(node: Node): Element | null {
  return node.nodeType === 1 ? (node as Element) : node.parentElement
}

/** The `DOCUMENT_PREVIEW_CLASS` root that carries the source attributes. */
export function documentPreviewRootOf(node: Node): Element | null {
  return elementOf(node)?.closest(`.${DOCUMENT_PREVIEW_CLASS}[${SOURCE_SHA_ATTR}]`) ?? null
}

function cellPosition(ref: string): { column: number; row: number } | null {
  const match = /^([A-Z]{1,3})([0-9]{1,7})$/.exec(ref)

  if (!match) {
    return null
  }

  const column = Array.from(match[1]).reduce((value, char) => value * 26 + char.charCodeAt(0) - 64, 0)

  return { column, row: Number(match[2]) }
}

function columnName(column: number): string {
  let name = ''

  for (let value = column; value > 0; value = Math.floor((value - 1) / 26)) {
    name = String.fromCharCode(65 + ((value - 1) % 26)) + name
  }

  return name
}

function sheetRange(startCell: Element, endCell: Element): string | null {
  const a = cellPosition(startCell.getAttribute('data-cell') ?? '')
  const b = cellPosition(endCell.getAttribute('data-cell') ?? '')

  if (!a || !b) {
    return null
  }

  const top = `${columnName(Math.min(a.column, b.column))}${Math.min(a.row, b.row)}`
  const bottom = `${columnName(Math.max(a.column, b.column))}${Math.max(a.row, b.row)}`

  return top === bottom ? top : `${top}:${bottom}`
}

interface CaptureOptions {
  /** Defaults to 'edit' for Office files; PDFs always default to 'annotate'. */
  intent?: DocumentAnchorIntent
  provenance?: DocumentSelectionAnchor['provenance']
}

function finish(
  source: DocumentPreviewSource,
  location: DocumentAnchorLocation,
  text: string,
  occurrence: { index: number; total: number },
  options: CaptureOptions
): DocumentSelectionAnchor {
  return {
    excerpt: boundDocumentExcerpt(text),
    excerptLength: text.length,
    fingerprint: source.fingerprint,
    intent: options.intent ?? (location.kind === 'pdf-page' ? 'annotate' : 'edit'),
    location,
    occurrence,
    path: source.path,
    ...(options.provenance ? { provenance: options.provenance } : {}),
    version: 1
  }
}

function shapeLocation(shape: Element, slide: Element): ShapeLocation | null {
  const shapeId = shape.getAttribute('data-shape-id') ?? ''
  const kind = shape.getAttribute('data-shape-kind')
  const anchorId = slide.getAttribute('data-anchor') ?? ''

  if (!/^\d+$/.test(shapeId) || !/^slide\d+$/.test(anchorId)) {
    return null
  }

  return {
    anchorId,
    kind: 'shape',
    shapeId,
    shapeKind: kind === 'chart' || kind === 'table' ? kind : 'text',
    slidePart: slide.getAttribute('data-slide-part') ?? ''
  }
}

/** Spreadsheet: cells → A1 range on one sheet. */
function sheetRangeLocation(startCell: Element, endCell: Element, sheet: Element): DocumentAnchorLocation | null {
  const cellRange = sheet === endCell.closest('[data-anchor^="sheet"]') ? sheetRange(startCell, endCell) : null

  return cellRange
    ? {
        anchorId: sheet.getAttribute('data-anchor') ?? '',
        kind: 'range',
        range: cellRange,
        sheetName: sheet.getAttribute('data-sheet-name') ?? ''
      }
    : null
}

/** Slide: one shape on one slide, with character offsets inside that shape. */
function shapeRangeLocation(
  range: Range,
  text: string,
  shape: Element,
  slide: Element,
  endElement: Element
): DocumentAnchorLocation | null {
  const endShape = endElement.closest('[data-shape-id]')
  const location = shapeLocation(shape, slide)

  if (!location || !endShape || endShape.closest('[data-anchor^="slide"]') !== slide) {
    return null
  }

  if (endShape.getAttribute('data-shape-id') !== shape.getAttribute('data-shape-id')) {
    return null
  }

  // A shape renders as several sibling blocks (one per paragraph); offsets
  // count through every block of that shape in order.
  const blocks = Array.from(slide.querySelectorAll(`[data-shape-id="${quoteAttr(location.shapeId)}"]`))
  const before = blocks
    .slice(0, blocks.indexOf(shape))
    .reduce((sum, block) => sum + (block.textContent ?? '').length, 0)
  const start = before + textOffsetWithin(shape, range.startContainer, range.startOffset)

  return { ...location, end: start + text.length, start }
}

/** Word: one paragraph or one table. */
function blockRangeLocation(
  range: Range,
  text: string,
  startElement: Element,
  endElement: Element
): DocumentAnchorLocation | null {
  const block = startElement.closest(BLOCK_SELECTOR)

  if (!block || endElement.closest(BLOCK_SELECTOR) !== block) {
    return null
  }

  const start = textOffsetWithin(block, range.startContainer, range.startOffset)
  const paraId = block.getAttribute('data-para-id') ?? undefined

  return {
    anchorId: block.getAttribute('data-anchor') ?? '',
    end: start + text.length,
    kind: 'block',
    start,
    ...(paraId ? { paraId } : {})
  }
}

/** Route a selection to the sheet, slide or Word locator by where it starts. */
function locationOfRange(
  range: Range,
  text: string,
  startElement: Element,
  endElement: Element
): DocumentAnchorLocation | null {
  const shape = startElement.closest('[data-shape-id]')
  const slide = shape?.closest('[data-anchor^="slide"]')

  if (shape && slide) {
    return shapeRangeLocation(range, text, shape, slide, endElement)
  }

  return blockRangeLocation(range, text, startElement, endElement)
}

/**
 * Anchor a text selection inside a rendered document. Returns null when the
 * selection is outside a preview, collapsed, or crosses objects (two
 * paragraphs, two shapes, two sheets): the caller asks for a narrower one.
 */
export function anchorFromDocumentRange(range: Range, options: CaptureOptions = {}): DocumentSelectionAnchor | null {
  const root = documentPreviewRootOf(range.commonAncestorContainer)
  const source = root && readDocumentPreviewSource(root)

  if (!root || !source || range.collapsed) {
    return null
  }

  const startElement = elementOf(range.startContainer)
  const endElement = elementOf(range.endContainer)

  if (!startElement || !endElement) {
    return null
  }

  const startCell = startElement.closest('[data-cell]')
  const endCell = endElement.closest('[data-cell]')
  const sheet = startCell?.closest('[data-anchor^="sheet"]')

  if (startCell && endCell && sheet) {
    const location = sheetRangeLocation(startCell, endCell, sheet)

    return location?.kind === 'range' ? sheetAnchor(source, location, sheet, options) : null
  }

  const text = range.toString()

  if (!text.trim()) {
    return null
  }

  const globalStart = textOffsetWithin(root, range.startContainer, range.startOffset)
  const occurrence = countOccurrences(root.textContent ?? '', text, globalStart)
  const location = locationOfRange(range, text, startElement, endElement)

  return location ? finish(source, location, text, occurrence, options) : null
}

/** A rectangle has one identity, independent of which characters the drag touched. */
function sheetAnchor(
  source: DocumentPreviewSource,
  location: Extract<DocumentAnchorLocation, { kind: 'range' }>,
  sheet: Element,
  options: CaptureOptions
): DocumentSelectionAnchor | null {
  const [first, last = first] = location.range.split(':')
  const a = cellPosition(first)
  const b = cellPosition(last)

  if (!a || !b) {
    return null
  }

  let prefix = ''
  let length = 0

  // Walk rendered cells in row order, not every coordinate in a sparse sheet.
  const cells =
    first === last ? sheet.querySelectorAll(`[data-cell="${first}"]`) : sheet.querySelectorAll('[data-cell]')

  for (const cell of cells) {
    const pos = cellPosition(cell.getAttribute('data-cell') ?? '')

    if (!pos || pos.row < a.row || pos.row > b.row || pos.column < a.column || pos.column > b.column) {
      continue
    }

    const value = (cell.textContent ?? '').replace(/\s+/g, ' ').trim()

    if (value) {
      const separator = length ? ' ' : ''

      length += separator.length + value.length
      if (prefix.length < DOCUMENT_EXCERPT_MAX_CHARS) {
        prefix += (separator + value).slice(0, DOCUMENT_EXCERPT_MAX_CHARS - prefix.length)
      }
    }
  }

  if (!length) {
    return null
  }

  const anchor = finish(source, location, prefix, { index: 1, total: 1 }, options)

  return {
    ...anchor,
    excerpt: length > DOCUMENT_EXCERPT_MAX_CHARS ? clippedExcerpt(prefix, DOCUMENT_EXCERPT_MAX_CHARS) : prefix,
    excerptLength: length
  }
}

/**
 * Anchor a whole object the user picked (a chart or other slide shape, a
 * paragraph, a table, a sheet cell) rather than dragged across.
 */
export function anchorFromDocumentElement(
  element: Element,
  options: CaptureOptions = {}
): DocumentSelectionAnchor | null {
  const root = documentPreviewRootOf(element)
  const source = root && readDocumentPreviewSource(root)

  if (!root || !source) {
    return null
  }

  const shape = element.closest('[data-shape-id]')
  const slide = shape?.closest('[data-anchor^="slide"]')

  if (shape && slide) {
    const location = shapeLocation(shape, slide)
    const blocks = location
      ? Array.from(slide.querySelectorAll(`[data-shape-id="${quoteAttr(location.shapeId)}"]`))
      : []
    const text = blocks.map(block => block.textContent ?? '').join('\n')

    return location ? finish(source, location, text, { index: 1, total: 1 }, options) : null
  }

  const cell = element.closest('[data-cell]')
  const sheet = cell?.closest('[data-anchor^="sheet"]')

  if (cell && sheet) {
    const location = sheetRangeLocation(cell, cell, sheet)

    return location?.kind === 'range' ? sheetAnchor(source, location, sheet, options) : null
  }

  const block = element.closest(BLOCK_SELECTOR)

  if (!block) {
    return null
  }

  const text = block.textContent ?? ''
  const occurrence = countOccurrences(root.textContent ?? '', text, textOffsetWithin(root, block, 0))
  const paraId = block.getAttribute('data-para-id') ?? undefined

  return finish(
    source,
    {
      anchorId: block.getAttribute('data-anchor') ?? '',
      end: text.length,
      kind: 'block',
      start: 0,
      ...(paraId ? { paraId } : {})
    },
    text,
    occurrence,
    options
  )
}

/**
 * Anchor text on a PDF page. The PDF viewer is native, so the caller supplies
 * the page and selected text (and the occurrence when the page repeats it).
 * Read-only by default: the request asks for an annotation, not a rewrite.
 */
export function anchorFromPdfSelection(
  source: DocumentPreviewSource,
  selection: { occurrence?: { index: number; total: number }; page: number; text: string },
  options: CaptureOptions = {}
): DocumentSelectionAnchor | null {
  if (!Number.isInteger(selection.page) || selection.page < 1 || !selection.text.trim()) {
    return null
  }

  return finish(
    source,
    { kind: 'pdf-page', page: selection.page },
    selection.text,
    selection.occurrence ?? { index: 1, total: 1 },
    options
  )
}

// ---------------------------------------------------------------------------
// Resolve (same bytes, fresh render) and revalidate (at send)
// ---------------------------------------------------------------------------

/** Value for a double-quoted attribute selector (anchors come from storage too). */
function quoteAttr(value: string): string {
  return value.replace(/["\\]/g, char => `\\${char}`)
}

/**
 * Find the anchored element in a render of the SAME bytes and confirm the
 * excerpt still sits at the recorded offset. Null when the root shows other
 * bytes or the text at that position no longer matches.
 */
export function resolveDocumentAnchor(root: Element, anchor: DocumentSelectionAnchor): Element | null {
  const source = readDocumentPreviewSource(root)

  if (!source || source.path !== anchor.path || !sameDocumentFingerprint(source.fingerprint, anchor.fingerprint)) {
    return null
  }

  const { location } = anchor

  if (location.kind === 'pdf-page') {
    return null
  }

  const scoped = root.querySelector(`[data-anchor="${quoteAttr(location.anchorId)}"]`)

  if (!scoped) {
    return null
  }

  if (location.kind === 'range') {
    const first = location.range.split(':')[0]

    return scoped.querySelector(`[data-cell="${quoteAttr(first)}"]`) ? scoped : null
  }

  const target =
    location.kind === 'shape' ? scoped.querySelector(`[data-shape-id="${quoteAttr(location.shapeId)}"]`) : scoped

  if (!target || typeof location.start !== 'number' || typeof location.end !== 'number') {
    return target
  }

  const blocks =
    location.kind === 'shape'
      ? Array.from(scoped.querySelectorAll(`[data-shape-id="${quoteAttr(location.shapeId)}"]`))
      : [target]
  const text = blocks.map(block => block.textContent ?? '').join('')
  const found = text.slice(location.start, location.end)

  return boundDocumentExcerpt(found) === anchor.excerpt ? target : null
}

export type DocumentAnchorCheck =
  | { anchor: DocumentSelectionAnchor; status: 'current' }
  /** The file's bytes differ from the ones the selection was made on: re-anchor. */
  | { anchor: DocumentSelectionAnchor; now: DocumentFingerprint; status: 'changed' }
  /** The file could not be read (moved, deleted, permission). */
  | { anchor: DocumentSelectionAnchor; status: 'unreadable' }

/**
 * Re-read every anchored file once and compare its bytes with the anchor's
 * fingerprint. Call this at send time, after any wait on the user.
 */
export async function revalidateDocumentAnchors(
  anchors: readonly DocumentSelectionAnchor[],
  read: (path: string) => Promise<Uint8Array | null>
): Promise<DocumentAnchorCheck[]> {
  const fingerprints = new Map<string, Promise<DocumentFingerprint | null>>()

  const current = (path: string) => {
    let pending = fingerprints.get(path)

    if (!pending) {
      pending = read(path).then(
        bytes => (bytes ? fingerprintDocumentBytes(bytes) : null),
        () => null
      )
      fingerprints.set(path, pending)
    }

    return pending
  }

  return Promise.all(
    anchors.map(async (anchor): Promise<DocumentAnchorCheck> => {
      const now = await current(anchor.path)

      if (!now) {
        return { anchor, status: 'unreadable' }
      }

      return sameDocumentFingerprint(now, anchor.fingerprint)
        ? { anchor, status: 'current' }
        : { anchor, now, status: 'changed' }
    })
  )
}

/** Thrown by `requireCurrentDocumentAnchors` so a send stops instead of guessing. */
export class DocumentAnchorStaleError extends Error {
  readonly stale: DocumentAnchorCheck[]

  constructor(stale: DocumentAnchorCheck[]) {
    const names = [...new Set(stale.map(check => check.anchor.path.split(/[\\/]/).pop()))].join(', ')

    super(`Re-select in ${names}: the file changed or is unreadable since the selection was made.`)
    this.name = 'DocumentAnchorStaleError'
    this.stale = stale
  }
}

/** Send-time gate: resolves only when every anchor still matches its file's bytes. */
export async function requireCurrentDocumentAnchors(
  anchors: readonly DocumentSelectionAnchor[],
  read: (path: string) => Promise<Uint8Array | null>
): Promise<void> {
  const stale = (await revalidateDocumentAnchors(anchors, read)).filter(check => check.status !== 'current')

  if (stale.length > 0) {
    throw new DocumentAnchorStaleError(stale)
  }
}

// ---------------------------------------------------------------------------
// Presentation
// ---------------------------------------------------------------------------

/** Stable key for de-duplicating chips: same file version, same object, same span. */
export function documentAnchorKey(anchor: DocumentSelectionAnchor): string {
  const key: unknown[] = [anchor.path, anchor.fingerprint.sha256, anchor.location, anchor.occurrence.index]

  // A PDF page carries no offsets, so two different quotes on one page differ only by text.
  return JSON.stringify(anchor.location.kind === 'pdf-page' ? [...key, anchor.excerpt] : key)
}

function ordinal(value: number): string {
  const tens = value % 100

  if (tens >= 11 && tens <= 13) {
    return `${value}th`
  }

  return `${value}${['th', 'st', 'nd', 'rd'][value % 10] ?? 'th'}`
}

function describeLocation(location: DocumentAnchorLocation): string {
  switch (location.kind) {
    case 'block':
      return `${location.anchorId.startsWith('t') ? 'table' : 'paragraph'} ${location.anchorId}${
        location.paraId ? ` (w14:paraId ${location.paraId})` : ''
      }, characters ${location.start}–${location.end}`
    case 'range':
      return `sheet "${location.sheetName}" (${location.anchorId}) range ${location.range}`
    case 'shape':
      return `${location.anchorId.replace('slide', 'slide ')} ${location.shapeKind} shape id ${location.shapeId}${
        location.slidePart ? ` (${location.slidePart})` : ''
      }${typeof location.start === 'number' ? `, characters ${location.start}–${location.end}` : ''}`
    case 'pdf-page':
      return `page ${location.page}`
  }
}

/**
 * Plain-text reference for the composer: where the selection is, which file
 * version it was made on, what the request may do, and the bounded excerpt.
 * The composer decides where this text goes; it is never the whole file.
 */
export function describeDocumentAnchor(anchor: DocumentSelectionAnchor): string {
  const name = anchor.path.split(/[\\/]/).pop() || anchor.path
  const where = describeLocation(anchor.location)
  const which =
    anchor.occurrence.total > 1 ? `; ${ordinal(anchor.occurrence.index)} of ${anchor.occurrence.total} matches` : ''
  const intent =
    anchor.intent === 'annotate'
      ? 'annotate only: add a comment or highlight, do not rewrite the file'
      : 'edit this object only'
  const clipped = anchor.excerpt.length < anchor.excerptLength ? ' (excerpt clipped)' : ''
  const provenance =
    anchor.provenance === 'user-provided'
      ? ['Location and text were typed by the user, not read from the file: find the quote on that page first.']
      : []

  return [
    `Document selection in ${anchor.path} — ${where}${which}.`,
    `File version sha256:${anchor.fingerprint.sha256.slice(0, 16)} (${anchor.fingerprint.byteSize} bytes); ${intent}.`,
    ...provenance,
    `Selected text in ${name}${clipped}:`,
    ...anchor.excerpt.split('\n').map(line => `> ${line}`)
  ].join('\n')
}
