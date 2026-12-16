import { strFromU8, unzipSync } from 'fflate'

/**
 * DOCUMENT PREVIEW — Office/ODF files are ZIP archives full of XML, so the
 * preview pane can render them without a native converter: unzip the parts we
 * need, walk the markup, and emit a small, sanitizable HTML fragment.
 *
 * The pane used to answer a `.docx` with "this looks like a binary file",
 * because the byte sniffer only knows text vs binary. For these extensions the
 * extension wins: the renderer below produces the fragment, and anything it
 * cannot read raises a readable reason instead of the binary warning.
 */

/** ZIP-based Office/ODF containers this module can render. */
export const DOCUMENT_EXTENSIONS = new Set([
  '.docm',
  '.docx',
  '.dotm',
  '.dotx',
  '.ods',
  '.odt',
  '.odp',
  '.otp',
  '.ots',
  '.ott',
  '.potm',
  '.potx',
  '.ppsm',
  '.ppsx',
  '.pptm',
  '.pptx',
  '.xlsm',
  '.xlsx',
  '.xltm',
  '.xltx'
])

/** Office 97-2003 OLE containers: no XML inside, so they get an explicit
 *  "open it in the editor" answer rather than a parsed preview. */
export const LEGACY_DOCUMENT_EXTENSIONS = new Set(['.doc', '.dot', '.pps', '.ppt', '.xls', '.xlt'])

const W_NS = new Set([
  'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
  'http://purl.oclc.org/ooxml/wordprocessingml/main'
])
const A_NS = new Set([
  'http://schemas.openxmlformats.org/drawingml/2006/main',
  'http://purl.oclc.org/ooxml/drawingml/main'
])
const IMAGE_MIME: Record<string, string> = {
  '.bmp': 'image/bmp',
  '.gif': 'image/gif',
  '.jpeg': 'image/jpeg',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.webp': 'image/webp'
}

/** Per-image and whole-document budgets: a scanned 30 MB docx must not lock the
 *  renderer while it base64-encodes every photo it contains. */
const MAX_IMAGE_BYTES = 3 * 1024 * 1024
const MAX_IMAGES_BYTES = 8 * 1024 * 1024
const MAX_SHEETS = 8
const MAX_SHEET_ROWS = 500
const MAX_SHEET_COLUMNS = 64
const MAX_SLIDES = 80
/** Largest container the pane reads at all; bigger files get an explicit
 *  "too large" fallback instead of a stalled renderer. */
export const DOCUMENT_PREVIEW_MAX_BYTES = 16 * 1024 * 1024
/** Zip-bomb guard: the sum of the parts we inflate. */
const MAX_UNCOMPRESSED_BYTES = 96 * 1024 * 1024
const MAX_ANCHORS = 4000
/** Total `text:s` spaces one ODF document may expand to. */
const MAX_ODF_EXPANDED_SPACES = 1_000_000
const OLE_MAGIC = [0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1]

/** Why a container could not be rendered; the pane picks its fallback copy from this. */
export type DocumentPreviewFailure = 'corrupt' | 'encrypted' | 'legacy' | 'too-large' | 'unsupported'

/** A stable handle on a rendered object, mirrored on the DOM as `data-anchor`.
 *  Paragraph ids prefer Word's own `w14:paraId`, which survives edits. */
export interface DocumentAnchor {
  id: string
  kind: 'paragraph' | 'sheet' | 'slide' | 'table'
  label: string
}

/** Active or remote content the preview saw and deliberately did not run or fetch. */
export interface DocumentActiveContent {
  embeddedObjects: number
  externalLinks: number
  macros: boolean
}

type RenderedBody = Omit<DocumentPreviewRender, 'activeContent'>

export interface DocumentPreviewRender {
  activeContent: DocumentActiveContent
  anchors: DocumentAnchor[]
  html: string
  /** True when sheets/rows were clipped to keep the pane responsive. */
  truncated: boolean
}

export function documentPreviewExtension(value: string): string {
  const base = value.split(/[\\/]/).filter(Boolean).pop() || value
  const idx = base.lastIndexOf('.')

  return idx > 0 ? base.slice(idx).toLowerCase() : ''
}

export function isDocumentPreviewPath(value: string): boolean {
  const ext = documentPreviewExtension(value)

  return DOCUMENT_EXTENSIONS.has(ext) || LEGACY_DOCUMENT_EXTENSIONS.has(ext)
}

export function isLegacyDocumentPath(value: string): boolean {
  return LEGACY_DOCUMENT_EXTENSIONS.has(documentPreviewExtension(value))
}

/** Reasons shown in the pane; kept technical and short on purpose. */
export class DocumentPreviewError extends Error {
  readonly reason: string
  readonly failure: DocumentPreviewFailure

  constructor(reason: string, failure: DocumentPreviewFailure = 'corrupt') {
    super(reason)
    this.name = 'DocumentPreviewError'
    this.reason = reason
    this.failure = failure
  }
}

/** The fallback card a failed document read or render maps to, or null for an
 *  unrelated error. A read the file layer refused for size (local IPC `EFBIG`
 *  under the user's data-URL cap, a gateway `413 File too large`) is the same
 *  outcome as the renderer's own cap: the target's `byteSize` is unknown for
 *  remote files, so the pre-read gate cannot catch it first. */
export function documentPreviewFailureOf(error: unknown): DocumentPreviewFailure | null {
  if (error instanceof DocumentPreviewError) {
    return error.failure
  }

  if (!error || typeof error !== 'object') {
    return null
  }

  const { code, message, statusCode } = error as { code?: unknown; message?: unknown; statusCode?: unknown }

  if (code === 'EFBIG' || statusCode === 413) {
    return 'too-large'
  }

  // IPC and the gateway transport keep only the message: `...file is too large (...)`, `413: ...`.
  return typeof message === 'string' && /\b413\b|\bEFBIG\b|too large/i.test(message) ? 'too-large' : null
}

function hasOleSignature(bytes: Uint8Array): boolean {
  return bytes.length >= OLE_MAGIC.length && OLE_MAGIC.every((value, index) => bytes[index] === value)
}

/** Password-protected OOXML is an OLE compound file whose directory names an
 *  `EncryptedPackage` stream (UTF-16LE); it is never a ZIP. */
function isEncryptedOoxml(bytes: Uint8Array): boolean {
  const needle = Array.from('EncryptedPackage').flatMap(char => [char.charCodeAt(0), 0])
  const limit = Math.min(bytes.length, 4 * 1024 * 1024) - needle.length

  outer: for (let index = 0; index <= limit; index += 1) {
    for (let offset = 0; offset < needle.length; offset += 1) {
      if (bytes[index + offset] !== needle[offset]) {
        continue outer
      }
    }

    return true
  }

  return false
}

function wantedPart(name: string): boolean {
  return (
    name === '[Content_Types].xml' ||
    name === 'content.xml' ||
    name === 'META-INF/manifest.xml' ||
    name === 'word/document.xml' ||
    name === 'word/styles.xml' ||
    name === 'xl/workbook.xml' ||
    name === 'xl/sharedStrings.xml' ||
    name === 'xl/styles.xml' ||
    name === 'ppt/presentation.xml' ||
    name.endsWith('.rels') ||
    /^word\/media\//.test(name) ||
    /^xl\/worksheets\/[^/]+\.xml$/.test(name) ||
    /^ppt\/slides\/[^/]+\.xml$/.test(name)
  )
}

/** Count what the preview refuses to execute or fetch: VBA projects, OLE/ActiveX
 *  embeddings and every `TargetMode="External"` relationship (remote images,
 *  linked templates, hyperlinks). The renderer drops all of them. */
function scanActiveContent(names: string[], zip: Record<string, Uint8Array>): DocumentActiveContent {
  let externalLinks = 0

  for (const [name, bytes] of Object.entries(zip)) {
    if (name.endsWith('.rels')) {
      externalLinks += (strFromU8(bytes).match(/TargetMode\s*=\s*["']External["']/gi) ?? []).length
    }
  }

  return {
    embeddedObjects: names.filter(name => /(?:^|\/)(?:embeddings|activeX)\/[^/]+$/i.test(name)).length,
    externalLinks,
    macros: names.some(name => /(?:^|\/)vbaProject\.bin$/i.test(name) || /^Basic\//.test(name))
  }
}

export function renderDocumentPreview(bytes: Uint8Array, path: string): DocumentPreviewRender {
  const ext = documentPreviewExtension(path)

  if (LEGACY_DOCUMENT_EXTENSIONS.has(ext)) {
    throw new DocumentPreviewError(
      `Legacy ${ext} (Office 97-2003) files are not XML — open the file in its editor or save it as ${legacySibling(ext)}.`,
      'legacy'
    )
  }

  if (!DOCUMENT_EXTENSIONS.has(ext)) {
    throw new DocumentPreviewError(`No inline renderer for ${ext || 'this file type'}.`, 'unsupported')
  }

  if (bytes.byteLength > DOCUMENT_PREVIEW_MAX_BYTES) {
    throw new DocumentPreviewError(
      `${ext.toUpperCase()} is larger than the ${DOCUMENT_PREVIEW_MAX_BYTES / (1024 * 1024)} MB inline preview limit.`,
      'too-large'
    )
  }

  if (hasOleSignature(bytes)) {
    if (isEncryptedOoxml(bytes)) {
      throw new DocumentPreviewError(
        `This ${ext} is password-protected. Hermes does not decrypt documents for preview — open it in its editor.`,
        'encrypted'
      )
    }

    throw new DocumentPreviewError(
      `This file uses the Office 97-2003 binary format despite its ${ext} name — open it in its editor or re-save it as ${ext}.`,
      'legacy'
    )
  }

  const names: string[] = []
  let inflated = 0
  let zip: Record<string, Uint8Array>

  try {
    zip = unzipSync(bytes, {
      filter: file => {
        if (file.name.endsWith('/')) {
          return false
        }

        names.push(file.name)

        if (!wantedPart(file.name)) {
          return false
        }

        inflated += file.originalSize
        // Declared sizes can lie; fflate still bounds output to the declared size.
        return inflated <= MAX_UNCOMPRESSED_BYTES
      }
    })
  } catch {
    throw new DocumentPreviewError(
      `${ext.toUpperCase()} container is not a readable ZIP archive — the file may be corrupt or password-protected.`
    )
  }

  if (inflated > MAX_UNCOMPRESSED_BYTES) {
    throw new DocumentPreviewError(
      `${ext.toUpperCase()} expands past the ${MAX_UNCOMPRESSED_BYTES / (1024 * 1024)} MB inline preview limit.`,
      'too-large'
    )
  }

  // A password-protected ODF stays a ZIP; only its manifest says the parts are
  // ciphertext, which would otherwise surface as "not well-formed XML".
  const manifest = zip['META-INF/manifest.xml']

  if (manifest && /<(?:[\w.-]+:)?encryption-data\b/.test(strFromU8(manifest))) {
    throw new DocumentPreviewError(
      `This ${ext} is password-protected. Hermes does not decrypt documents for preview — open it in its editor.`,
      'encrypted'
    )
  }

  const activeContent = scanActiveContent(names, zip)
  const rendered = renderContainer(zip, ext)

  return { ...rendered, activeContent }
}

function renderContainer(zip: Record<string, Uint8Array>, ext: string): RenderedBody {
  if (typeof zip['content.xml'] !== 'undefined') {
    return { anchors: [], ...renderOpenDocument(zip, ext) }
  }

  if (typeof zip['word/document.xml'] !== 'undefined') {
    return renderWordDocument(zip)
  }

  if (typeof zip['xl/workbook.xml'] !== 'undefined') {
    return renderSpreadsheet(zip)
  }

  const slides = Object.keys(zip).filter(name => /^ppt\/slides\/[^/]+\.xml$/.test(name))

  if (slides.length > 0) {
    return renderPresentation(zip, slides)
  }

  throw new DocumentPreviewError(`Unrecognised ${ext.toUpperCase()} package — no document part found.`)
}

function pushAnchor(anchors: DocumentAnchor[], anchor: DocumentAnchor): string {
  if (anchors.length < MAX_ANCHORS) {
    anchors.push({ ...anchor, label: anchor.label.replace(/\s+/g, ' ').trim().slice(0, 80) })
  }

  return ` data-anchor="${escapeHtml(anchor.id)}"`
}

function legacySibling(ext: string): string {
  switch (ext) {
    case '.xls':
    case '.xlt':
      return '.xlsx'
    case '.ppt':
    case '.pps':
      return '.pptx'
    default:
      return '.docx'
  }
}

// ---------------------------------------------------------------------------
// Shared XML helpers
// ---------------------------------------------------------------------------

function parseXmlPart(source: string, part: string): Document {
  const parsed = new DOMParser().parseFromString(source, 'application/xml')

  if (parsed.getElementsByTagName('parsererror').length > 0) {
    throw new DocumentPreviewError(`${part} is not well-formed XML.`)
  }

  return parsed
}

function escapeHtml(value: string): string {
  return value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

function childElements(parent: Element | null | undefined): Element[] {
  if (!parent) {
    return []
  }

  return Array.from(parent.children)
}

function childrenNamed(parent: Element | null | undefined, name: string, ns?: Set<string>): Element[] {
  return childElements(parent).filter(child => child.localName === name && (!ns || ns.has(child.namespaceURI ?? '')))
}

function firstNamed(parent: Element | null | undefined, name: string, ns?: Set<string>): Element | undefined {
  return childrenNamed(parent, name, ns)[0]
}

function descendantsNamed(parent: Element | null | undefined, name: string, ns?: Set<string>): Element[] {
  if (!parent) {
    return []
  }

  return Array.from(parent.getElementsByTagNameNS('*', name)).filter(node => !ns || ns.has(node.namespaceURI ?? ''))
}

function attrValue(element: Element | null | undefined, name: string): string {
  if (!element) {
    return ''
  }

  const namespaced = element.getAttributeNS(element.namespaceURI ?? '', name)

  return namespaced ?? element.getAttribute(name) ?? ''
}

function relAttribute(element: Element | null | undefined, name: string): string {
  if (!element) {
    return ''
  }

  return (
    element.getAttributeNS('http://schemas.openxmlformats.org/officeDocument/2006/relationships', name) ??
    element.getAttribute(`r:${name}`) ??
    ''
  )
}

function toBase64(bytes: Uint8Array): string {
  let binary = ''
  const chunk = 0x8000

  for (let index = 0; index < bytes.length; index += chunk) {
    binary += String.fromCharCode(...bytes.subarray(index, index + chunk))
  }

  return btoa(binary)
}

function resolvePartPath(base: string, target: string): string {
  // A `/xl/worksheets/sheet1.xml` target is package-absolute, not relative to
  // the source part's folder (Excel writes both spellings).
  if (target.startsWith('/')) {
    return target.replace(/^\/+/, '')
  }

  const normalizedBase = base.replace(/\/[^/]*$/, '')
  const parts = normalizedBase.split('/').filter(Boolean)

  for (const segment of target.split('/')) {
    if (!segment || segment === '.') {
      continue
    }

    if (segment === '..') {
      parts.pop()
      continue
    }

    parts.push(segment)
  }

  return parts.join('/')
}

/** Relationship id → archive part, for images and worksheets. */
function readRelationships(zip: Record<string, Uint8Array>, part: string, base: string): Map<string, string> {
  const source = zip[part]

  if (!source) {
    return new Map()
  }

  const map = new Map<string, string>()
  const document = parseXmlPart(strFromU8(source), part)

  for (const relationship of descendantsNamed(document.documentElement, 'Relationship')) {
    const id = relationship.getAttribute('Id') ?? ''
    const target = relationship.getAttribute('Target') ?? ''
    const external = (relationship.getAttribute('TargetMode') ?? '').toLowerCase() === 'external'

    if (id && target && !external) {
      map.set(id, resolvePartPath(base, target))
    }
  }

  return map
}

// ---------------------------------------------------------------------------
// WordprocessingML (.docx / .docm)
// ---------------------------------------------------------------------------

interface DocxContext {
  anchors: DocumentAnchor[]
  /** Relationship id → image part; encoded lazily, once per part, by `docxImageFor`. */
  images: Map<string, string>
  encoded: Map<string, string>
  imageBudget: number
  truncated: boolean
  zip: Record<string, Uint8Array>
  paragraphs: number
  tables: number
}

function renderWordDocument(zip: Record<string, Uint8Array>): RenderedBody {
  const source = zip['word/document.xml']

  if (!source) {
    throw new DocumentPreviewError('DOCX has no word/document.xml part.')
  }

  const document = parseXmlPart(strFromU8(source), 'word/document.xml')
  const body = firstNamed(document.documentElement, 'body', W_NS) ?? document.documentElement
  const context: DocxContext = {
    anchors: [],
    encoded: new Map(),
    imageBudget: MAX_IMAGES_BYTES,
    truncated: false,
    images: docxImages(zip),
    paragraphs: 0,
    tables: 0,
    zip
  }
  const blocks = renderDocxBlocks(body, context)

  return { anchors: context.anchors, html: blocks, truncated: context.truncated }
}

function docxImages(zip: Record<string, Uint8Array>): Map<string, string> {
  const relationships = readRelationships(zip, 'word/_rels/document.xml.rels', 'word/document.xml')
  const images = new Map<string, string>()

  for (const [id, part] of relationships) {
    const mime = IMAGE_MIME[documentPreviewExtension(part)]

    if (!mime) {
      continue
    }

    const bytes = zip[part]

    if (!bytes) {
      continue
    }

    // Only the part name: thousands of ids may point at one image, and most
    // relationships are never drawn, so encoding waits for a real reference.
    images.set(id, part)
  }

  return images
}

function renderDocxBlocks(container: Element, context: DocxContext): string {
  const out: string[] = []
  const list = { items: [] as string[], level: 0, open: false }

  const flushList = () => {
    if (!list.open) {
      return
    }

    out.push(`<ul${list.level > 0 ? ` class="doc-list-${Math.min(list.level, 3)}"` : ''}>${list.items.join('')}</ul>`)
    list.items = []
    list.open = false
  }

  for (const child of childElements(container)) {
    if (child.localName === 'sdt') {
      flushList()
      const content = firstNamed(child, 'sdtContent', W_NS)
      out.push(content ? renderDocxBlocks(content, context) : '')
      continue
    }

    if (child.localName === 'tbl' && W_NS.has(child.namespaceURI ?? '')) {
      flushList()
      out.push(renderDocxTable(child, context))
      continue
    }

    if (child.localName !== 'p' || !W_NS.has(child.namespaceURI ?? '')) {
      continue
    }

    const numbered = docxListLevel(child)

    if (numbered >= 0) {
      if (list.open && list.level !== numbered) {
        flushList()
      }

      list.level = numbered
      list.open = true
      const body = renderDocxParagraphBody(child, context)
      list.items.push(`<li${docxParagraphAnchor(child, body, context)}>${body}</li>`)
      continue
    }

    flushList()
    out.push(renderDocxParagraph(child, context))
  }

  flushList()

  return out.filter(Boolean).join('')
}

/** `p<N>` counts every paragraph in document order (tables included); Word's
 *  `w14:paraId`, when present, rides along as a stable id across edits. */
function docxParagraphAnchor(paragraph: Element, body: string, context: DocxContext): string {
  context.paragraphs += 1
  const paraId = paragraph.getAttributeNS('http://schemas.microsoft.com/office/word/2010/wordml', 'paraId') ?? ''
  const attribute = pushAnchor(context.anchors, {
    id: `p${context.paragraphs}`,
    kind: 'paragraph',
    label: body.replace(/<[^>]*>/g, '')
  })

  return /^[0-9A-Fa-f]{8}$/.test(paraId) ? `${attribute} data-para-id="${paraId.toUpperCase()}"` : attribute
}

function docxListLevel(paragraph: Element): number {
  const properties = firstNamed(paragraph, 'pPr', W_NS)
  const numbering = properties ? firstNamed(properties, 'numPr', W_NS) : undefined

  if (!numbering) {
    return -1
  }

  const level = firstNamed(numbering, 'ilvl', W_NS)

  return Math.max(0, Math.min(3, Number(attrValue(level, 'val') || '0') || 0))
}

function docxHeadingLevel(styleId: string): number {
  const match = /(\d)\s*$/.exec(styleId)

  if (!match) {
    return 0
  }

  if (!/^(?:heading|titre|t[íi]tulo|berschrift|kop|rubrik|заголовок|标题|見出し|제목)/i.test(styleId)) {
    return 0
  }

  const level = Number(match[1])

  return level >= 1 && level <= 6 ? level : 0
}

function docxToggle(properties: Element | undefined, name: string): boolean {
  const element = firstNamed(properties, name, W_NS)

  if (!element) {
    return false
  }

  const value = attrValue(element, 'val')

  return value === '' || !/^(?:0|false|off)$/i.test(value)
}

function renderDocxParagraph(paragraph: Element, context: DocxContext): string {
  const properties = firstNamed(paragraph, 'pPr', W_NS)
  const styleId = attrValue(properties ? firstNamed(properties, 'pStyle', W_NS) : undefined, 'val')
  const level = docxHeadingLevel(styleId)
  const body = renderDocxParagraphBody(paragraph, context)
  const anchor = docxParagraphAnchor(paragraph, body, context)

  if (!body.trim() && !body.includes('<img')) {
    return `<p class="doc-empty"${anchor}></p>`
  }

  const classes: string[] = []
  const alignment = attrValue(properties ? firstNamed(properties, 'jc', W_NS) : undefined, 'val')

  if (alignment === 'center') {
    classes.push('doc-center')
  } else if (alignment === 'right' || alignment === 'end') {
    classes.push('doc-right')
  } else if (alignment === 'both') {
    classes.push('doc-justify')
  }

  const indent = properties ? firstNamed(properties, 'ind', W_NS) : undefined
  const indentValue = Number(attrValue(indent, 'left') || attrValue(indent, 'start') || '0')
  const style = indentValue > 0 ? ` style="margin-left:${Math.min(240, Math.round(indentValue / 15))}px"` : ''
  const classAttribute = classes.length > 0 ? ` class="${classes.join(' ')}"` : ''

  if (level > 0) {
    return `<h${level}${classAttribute}${style}${anchor}>${body}</h${level}>`
  }

  return `<p${classAttribute}${style}${anchor}>${body}</p>`
}

function renderDocxParagraphBody(paragraph: Element, context: DocxContext): string {
  const parts: string[] = []

  for (const child of childElements(paragraph)) {
    const name = child.localName

    if (name === 'r' && W_NS.has(child.namespaceURI ?? '')) {
      parts.push(renderDocxRun(child, context))
      continue
    }

    if (
      name === 'hyperlink' ||
      name === 'ins' ||
      name === 'smartTag' ||
      name === 'fldSimple' ||
      name === 'customXml' ||
      name === 'sdtContent'
    ) {
      parts.push(renderDocxParagraphBody(child, context))
    }
  }

  return parts.join('')
}

function renderDocxRun(run: Element, context: DocxContext): string {
  let html = ''

  for (const child of childElements(run)) {
    switch (child.localName) {
      case 'br':
      case 'cr':
        html += '<br/>'
        break
      case 'drawing':
        html += renderDocxDrawing(child, context)
        break
      case 'imagedata':
        html += renderDocxImageReference(child, context)
        break
      case 'noBreakHyphen':
        html += '&#8209;'
        break
      case 't':
        html += escapeHtml(child.textContent ?? '')
        break
      case 'tab':
        html += '<span class="doc-tab"></span>'
        break
      default:
        break
    }
  }

  if (!html) {
    return ''
  }

  const properties = firstNamed(run, 'rPr', W_NS)

  if (docxToggle(properties, 's')) {
    html = `<s>${html}</s>`
  }

  if (docxToggle(properties, 'u')) {
    html = `<u>${html}</u>`
  }

  if (docxToggle(properties, 'i')) {
    html = `<em>${html}</em>`
  }

  if (docxToggle(properties, 'b')) {
    html = `<strong>${html}</strong>`
  }

  return html
}

function renderDocxDrawing(drawing: Element, context: DocxContext): string {
  // `a:blip`/`v:imagedata` both carry the media relationship; the first id that
  // resolves wins (a picture can nest several DrawingML clones).
  for (const blip of descendantsNamed(drawing, 'blip')) {
    const html = docxImageFor(relAttribute(blip, 'embed'), context)

    if (html) {
      return html
    }
  }

  return ''
}

function renderDocxImageReference(node: Element, context: DocxContext): string {
  return docxImageFor(relAttribute(node, 'id'), context)
}

function docxImageFor(relId: string, context: DocxContext): string {
  if (!relId) {
    return ''
  }

  const part = context.images.get(relId)
  const bytes = part ? context.zip[part] : undefined

  // Every drawn copy repeats the data URL in the fragment, so each one is
  // charged, and the charge lands before any base64 string is built.
  if (!part || !bytes) {
    return ''
  }

  if (bytes.byteLength > MAX_IMAGE_BYTES || bytes.byteLength > context.imageBudget) {
    context.truncated = true
    return ''
  }

  context.imageBudget -= bytes.byteLength
  let dataUrl = context.encoded.get(part)

  if (!dataUrl) {
    dataUrl = `data:${IMAGE_MIME[documentPreviewExtension(part)]};base64,${toBase64(bytes)}`
    context.encoded.set(part, dataUrl)
  }

  return `<img class="doc-image" alt="" src="${dataUrl}"/>`
}

function renderDocxTable(table: Element, context: DocxContext): string {
  context.tables += 1
  const anchor = pushAnchor(context.anchors, {
    id: `t${context.tables}`,
    kind: 'table',
    label: `Table ${context.tables}`
  })
  const rows = childrenNamed(table, 'tr', W_NS)
  const head: string[] = []
  const body: string[] = []

  rows.forEach((row, index) => {
    const cells = childrenNamed(row, 'tc', W_NS).map(cell => {
      const properties = firstNamed(cell, 'tcPr', W_NS)
      const span = Number(attrValue(properties ? firstNamed(properties, 'gridSpan', W_NS) : undefined, 'val') || '1')
      const spanAttribute = span > 1 ? ` colspan="${Math.min(span, 32)}"` : ''
      const tag = index === 0 ? 'th' : 'td'

      return `<${tag}${spanAttribute}>${renderDocxBlocks(cell, context)}</${tag}>`
    })

    const html = `<tr>${cells.join('')}</tr>`

    if (index === 0 && rows.length > 1) {
      head.push(html)
    } else {
      body.push(html)
    }
  })

  const thead = head.length > 0 ? `<thead>${head.join('')}</thead>` : ''

  return `<table class="doc-table"${anchor}>${thead}<tbody>${body.join('')}</tbody></table>`
}

// ---------------------------------------------------------------------------
// SpreadsheetML (.xlsx / .xlsm)
// ---------------------------------------------------------------------------

interface SpreadsheetStyles {
  /** cellXfs order → numFmtId, so a cell's `s` attribute resolves to a format. */
  formats: number[]
  customFormats: Map<number, string>
}

/** What a date/time number format shows; `auto` = locale-dependent built-in (date, plus time when present). */
interface SerialFormat {
  ampm: boolean
  auto: boolean
  date: boolean
  /** `[h]`/`[m]`/`[s]`: a duration counted past 24 h, never a calendar date. */
  elapsed: '' | 'h' | 'm' | 's'
  /** Digits after the seconds (`ss.0` = 1). */
  fraction: number
  /** `mm:ss` shows no hour field. */
  hours: boolean
  seconds: boolean
  time: boolean
}

// ECMA-376 §18.8.30 built-ins. 27–31, 34–36 and 50–58 differ per locale (dates in
// one, times in another), so they take the `auto` shape.
const BUILTIN_SERIAL_FORMATS: Record<number, string> = {
  14: 'yyyy-mm-dd',
  15: 'd-mmm-yy',
  16: 'd-mmm',
  17: 'mmm-yy',
  18: 'h:mm AM/PM',
  19: 'h:mm:ss AM/PM',
  20: 'h:mm',
  21: 'h:mm:ss',
  22: 'yyyy-mm-dd h:mm',
  32: 'h:mm',
  33: 'h:mm:ss',
  45: 'mm:ss',
  46: '[h]:mm:ss',
  47: 'mm:ss.0'
}

const LOCALE_SERIAL_FORMAT_IDS = new Set([27, 28, 29, 30, 31, 34, 35, 36, 50, 51, 52, 53, 54, 55, 56, 57, 58])

const AUTO_SERIAL_FORMAT: SerialFormat = {
  ampm: false,
  auto: true,
  date: true,
  elapsed: '',
  fraction: 0,
  hours: true,
  seconds: false,
  time: false
}

function readSpreadsheetStyles(zip: Record<string, Uint8Array>): SpreadsheetStyles {
  const source = zip['xl/styles.xml']

  if (!source) {
    return { customFormats: new Map(), formats: [] }
  }

  const document = parseXmlPart(strFromU8(source), 'xl/styles.xml')
  const customFormats = new Map<number, string>()

  for (const format of descendantsNamed(document.documentElement, 'numFmt')) {
    const id = Number(format.getAttribute('numFmtId') ?? '')

    if (Number.isFinite(id)) {
      customFormats.set(id, format.getAttribute('formatCode') ?? '')
    }
  }

  const cellXfs = descendantsNamed(document.documentElement, 'cellXfs')[0]
  const formats = childElements(cellXfs).map(cell => Number(cell.getAttribute('numFmtId') ?? '0') || 0)

  return { customFormats, formats }
}

/** `workbookPr date1904` moves serial 0 from 1900-01-00 to 1904-01-01. */
function usesDate1904(workbook: Document): boolean {
  const flag = descendantsNamed(workbook.documentElement, 'workbookPr')[0]?.getAttribute('date1904') ?? ''

  return flag === '1' || flag.toLowerCase() === 'true'
}

function serialFormatFor(formatId: number, styles: SpreadsheetStyles): null | SerialFormat {
  const code = styles.customFormats.get(formatId) ?? BUILTIN_SERIAL_FORMATS[formatId]

  if (code !== undefined) {
    return parseSerialFormat(code)
  }

  return LOCALE_SERIAL_FORMAT_IDS.has(formatId) ? AUTO_SERIAL_FORMAT : null
}

function parseSerialFormat(code: string): null | SerialFormat {
  // Only the first (positive) section decides; literals, escapes and padding never do.
  const section = (code.match(/^(?:"[^"]*"|\\.|[^;])*/)?.[0] ?? '').replace(/"[^"]*"/g, '').replace(/[\\_*]./g, '')
  const elapsed = (/\[(h+|m+|s+)\]/i.exec(section)?.[1][0].toLowerCase() ?? '') as SerialFormat['elapsed']
  const ampm = /AM\/PM|A\/P/i.test(section)
  // Locale and colour blocks drop out; `[h]`-style duration brackets stay.
  const tokens = section
    .replace(/\[(?!(?:h+|m+|s+)\])[^\]]*\]/gi, '')
    .replace(/AM\/PM|A\/P/gi, '')
    .toLowerCase()
  const fraction = /(?:s+|\[s+\])\.(0+)/.exec(tokens)?.[1].length ?? 0

  if (!/[ymdhs]/.test(tokens) || /[#0?]/.test(tokens.replace(/(?:s+|\[s+\])\.0+/g, '').replace(/[ymdhs]/g, ''))) {
    return null
  }

  const time = /[hs]/.test(tokens) || elapsed !== ''

  return {
    ampm,
    auto: false,
    // 'm' is a month unless it sits beside hours or seconds.
    date: /[yd]/.test(tokens) || (/m/.test(tokens) && !time),
    elapsed,
    fraction,
    hours: /h/.test(tokens),
    seconds: /s/.test(tokens),
    time
  }
}

const pad2 = (input: number) => String(input).padStart(2, '0')

/** Excel serial day → `YYYY-MM-DD`, honouring the 1900 system's fictitious 1900-02-29. */
function serialDay(day: number, date1904: boolean): null | string {
  if (!date1904 && day === 0) {
    return '1900-01-00'
  }

  if (!date1904 && day === 60) {
    return '1900-02-29'
  }

  const epoch = date1904 ? Date.UTC(1904, 0, 1) : Date.UTC(1899, 11, day < 60 ? 31 : 30)
  const date = new Date(epoch + day * 86400000)
  const year = date.getUTCFullYear()

  if (Number.isNaN(date.getTime()) || year > 9999) {
    return null
  }

  return `${year}-${pad2(date.getUTCMonth() + 1)}-${pad2(date.getUTCDate())}`
}

function clockText(seconds: number, fraction: string, format: SerialFormat): string {
  const hours = Math.floor(seconds / 3600)
  const minutes = pad2(Math.floor((seconds % 3600) / 60))
  const tail = format.seconds ? `:${pad2(seconds % 60)}${fraction}` : ''

  if (!format.hours) {
    return `${minutes}${tail}`
  }

  if (format.ampm) {
    return `${hours % 12 || 12}:${minutes}${tail} ${hours < 12 ? 'AM' : 'PM'}`
  }

  return `${pad2(hours)}:${minutes}${tail}`
}

function elapsedText(seconds: number, fraction: string, format: SerialFormat): string {
  const tail = format.seconds ? `:${pad2(seconds % 60)}${fraction}` : ''

  if (format.elapsed === 'h') {
    return `${Math.floor(seconds / 3600)}:${pad2(Math.floor((seconds % 3600) / 60))}${tail}`
  }

  if (format.elapsed === 'm') {
    return `${Math.floor(seconds / 60)}${tail}`
  }

  return `${seconds}${fraction}`
}

/** A serial number as its format shows it, or null when Excel would show `####`. */
function formatSerial(value: number, format: SerialFormat, date1904: boolean): null | string {
  const scale = 10 ** format.fraction
  const units = Math.round(Math.abs(value) * 86400 * scale)
  const seconds = Math.floor(units / scale)
  const fraction = format.fraction > 0 ? `.${String(units % scale).padStart(format.fraction, '0')}` : ''

  if (format.elapsed) {
    return `${value < 0 ? '-' : ''}${elapsedText(seconds, fraction, format)}`
  }

  if (value < 0) {
    return null
  }

  const day = format.date && !format.time && !format.auto ? Math.floor(value) : Math.floor(seconds / 86400)
  const clock = seconds % 86400
  const parts: string[] = []

  if (format.date) {
    const text = serialDay(day, date1904)

    if (text === null) {
      return null
    }

    parts.push(text)
  }

  if (format.time || (format.auto && (clock > 0 || units % scale > 0))) {
    parts.push(clockText(clock, fraction, format))
  }

  return parts.join(' ')
}

function columnIndex(reference: string): number {
  const letters = /^[A-Z]+/i.exec(reference)?.[0] ?? ''

  let index = 0

  for (const letter of letters.toUpperCase()) {
    index = index * 26 + (letter.charCodeAt(0) - 64)
  }

  return Math.max(0, index - 1)
}

function readSharedStrings(zip: Record<string, Uint8Array>): string[] {
  const source = zip['xl/sharedStrings.xml']

  if (!source) {
    return []
  }

  const document = parseXmlPart(strFromU8(source), 'xl/sharedStrings.xml')

  return descendantsNamed(document.documentElement, 'si').map(item =>
    descendantsNamed(item, 't')
      .filter(node => node.parentElement?.localName !== 'rPh')
      .map(node => node.textContent ?? '')
      .join('')
  )
}

function renderSpreadsheet(zip: Record<string, Uint8Array>): RenderedBody {
  const workbookSource = zip['xl/workbook.xml']

  if (!workbookSource) {
    throw new DocumentPreviewError('XLSX has no xl/workbook.xml part.')
  }

  const workbook = parseXmlPart(strFromU8(workbookSource), 'xl/workbook.xml')
  const relationships = readRelationships(zip, 'xl/_rels/workbook.xml.rels', 'xl/workbook.xml')
  const sharedStrings = readSharedStrings(zip)
  const styles = readSpreadsheetStyles(zip)
  const date1904 = usesDate1904(workbook)
  const sheets = descendantsNamed(workbook.documentElement, 'sheet')
  const out: string[] = []
  const anchors: DocumentAnchor[] = []
  let truncated = false

  for (const sheet of sheets.slice(0, MAX_SHEETS)) {
    const relId = relAttribute(sheet, 'id')
    const part = relationships.get(relId) ?? `xl/worksheets/sheet${sheets.indexOf(sheet) + 1}.xml`
    const source = zip[part]

    if (!source) {
      continue
    }

    const document = parseXmlPart(strFromU8(source), part)
    const name = escapeHtml(sheet.getAttribute('name') ?? 'Sheet')
    const rows = descendantsNamed(document.documentElement, 'row')
    const rendered: string[] = []
    let columns = 0

    for (const row of rows.slice(0, MAX_SHEET_ROWS)) {
      const cells = descendantsNamed(row, 'c')
      const values: Array<RenderedCell & { ref: string }> = []

      for (const cell of cells) {
        const index = columnIndex(cell.getAttribute('r') ?? '')

        if (index >= MAX_SHEET_COLUMNS) {
          truncated = true
          continue
        }

        columns = Math.max(columns, index + 1)
        values[index] = { ...renderCell(cell, sharedStrings, styles, date1904), ref: cell.getAttribute('r') ?? '' }
      }

      const rowNumber = escapeHtml(row.getAttribute('r') ?? '')
      const cellsHtml = Array.from({ length: Math.max(columns, values.length) }, (_, index) => {
        const value = values[index]

        if (!value) {
          return '<td></td>'
        }

        const cellRef = /^[A-Z]{1,3}[0-9]{1,7}$/i.test(value.ref) ? ` data-cell="${value.ref.toUpperCase()}"` : ''

        return value.className
          ? `<td class="${value.className}"${cellRef}>${value.html}</td>`
          : `<td${cellRef}>${value.html}</td>`
      })

      rendered.push(`<tr><th class="doc-rownum">${rowNumber}</th>${cellsHtml.join('')}</tr>`)
    }

    if (rows.length > MAX_SHEET_ROWS) {
      truncated = true
    }

    const anchor = pushAnchor(anchors, {
      id: `sheet${sheets.indexOf(sheet) + 1}`,
      kind: 'sheet',
      label: sheet.getAttribute('name') ?? 'Sheet'
    })

    out.push(
      `<section class="doc-sheet"${anchor} data-sheet-name="${name}"><h2>${name}</h2><table class="doc-table doc-spreadsheet"><tbody>${rendered.join('')}</tbody></table></section>`
    )
  }

  if (sheets.length > MAX_SHEETS) {
    truncated = true
  }

  if (out.length === 0) {
    throw new DocumentPreviewError('This workbook has no readable worksheet.')
  }

  return { anchors, html: out.join(''), truncated }
}

interface RenderedCell {
  /** `doc-number` right-aligns figures; `doc-formula` marks a formula whose result was never saved. */
  className: '' | 'doc-formula' | 'doc-number'
  html: string
}

const textCell = (text: string): RenderedCell => ({ className: '', html: escapeHtml(text) })

function renderCell(
  cell: Element,
  sharedStrings: string[],
  styles: SpreadsheetStyles,
  date1904: boolean
): RenderedCell {
  const type = cell.getAttribute('t') ?? ''
  const cached = descendantsNamed(cell, 'v')[0]
  const raw = cached?.textContent ?? ''

  if (type === 's') {
    return textCell(sharedStrings[Number(raw)] ?? '')
  }

  if (type === 'inlineStr') {
    return textCell(
      descendantsNamed(cell, 't')
        .map(node => node.textContent ?? '')
        .join('')
    )
  }

  // A formula's string result (`str`, an empty one included), an error, or an
  // ISO date cell is stored text: a style never turns it into a number.
  if (type === 'str' && cached) {
    return textCell(raw)
  }

  if (type === 'b' && raw !== '') {
    return textCell(raw === '1' ? 'TRUE' : raw === '0' ? 'FALSE' : raw)
  }

  if (type === 'e' || type === 'd') {
    return textCell(raw)
  }

  if (raw === '') {
    const formula = descendantsNamed(cell, 'f')[0]

    // Saved without a calculated result (openpyxl never computes one): show the
    // formula itself rather than an empty cell. Shared-formula followers carry
    // no text of their own. Nothing is evaluated.
    return formula
      ? { className: 'doc-formula', html: escapeHtml(`=${formula.textContent?.trim() || '…'}`) }
      : textCell('')
  }

  return renderNumericCell(cell, raw, styles, date1904)
}

function renderNumericCell(cell: Element, raw: string, styles: SpreadsheetStyles, date1904: boolean): RenderedCell {
  const styleIndex = Number(cell.getAttribute('s') ?? '-1')
  const numeric = Number(raw)

  if (raw.trim() === '' || !Number.isFinite(numeric)) {
    return textCell(raw)
  }

  if (Number.isInteger(styleIndex) && styleIndex >= 0 && styleIndex < styles.formats.length) {
    const format = serialFormatFor(styles.formats[styleIndex], styles)
    const text = format ? formatSerial(numeric, format, date1904) : null

    if (text !== null) {
      return { className: 'doc-number', html: escapeHtml(text) }
    }
  }

  // Raw stored digits: an accountant wants the exact figure, not a rounded or
  // locale-reformatted string.
  return { className: 'doc-number', html: escapeHtml(raw) }
}

// ---------------------------------------------------------------------------
// PresentationML (.pptx)
// ---------------------------------------------------------------------------

function renderPresentation(zip: Record<string, Uint8Array>, slides: string[]): RenderedBody {
  const ordered = presentationOrder(zip, slides)
  const out: string[] = []
  const anchors: DocumentAnchor[] = []
  let truncated = false

  ordered.slice(0, MAX_SLIDES).forEach((part, position) => {
    const document = parseXmlPart(strFromU8(zip[part]), part)
    const index = position + 1
    const blocks: string[] = []
    let title = ''

    for (const shape of descendantsNamed(document.documentElement, 'sp')) {
      // Render every shape; the slide's label stays its FIRST title line.
      const shapeTitle = renderSlideShape(shape, blocks)

      title ||= shapeTitle
    }

    for (const frame of descendantsNamed(document.documentElement, 'graphicFrame')) {
      renderSlideFrame(frame, blocks)
    }

    const anchor = pushAnchor(anchors, { id: `slide${index}`, kind: 'slide', label: title || `Slide ${index}` })

    out.push(
      `<section class="doc-slide"${anchor} data-slide-part="${escapeHtml(part)}"><div class="doc-slide-label">#${index}</div>${blocks.join('') || '<p class="doc-empty"></p>'}</section>`
    )
  })

  if (ordered.length > MAX_SLIDES) {
    truncated = true
  }

  return { anchors, html: out.join(''), truncated }
}

/** `data-shape-id` from the shape's `cNvPr` id: the stable handle a later
 *  selection anchors to. Empty when the id is missing or not numeric. */
function slideShapeAttribute(shape: Element): string {
  const shapeId = descendantsNamed(shape, 'cNvPr')[0]?.getAttribute('id') ?? ''

  return /^\d+$/.test(shapeId) ? ` data-shape-id="${shapeId}"` : ''
}

/** One text shape's paragraphs into `blocks`; returns the first title line, if a title placeholder. */
function renderSlideShape(shape: Element, blocks: string[]): string {
  const placeholderType = (descendantsNamed(shape, 'ph')[0]?.getAttribute('type') ?? '').toLowerCase()
  const isTitle = placeholderType === 'title' || placeholderType === 'ctrtitle'
  const shapeAttribute = slideShapeAttribute(shape)
  let title = ''

  for (const paragraph of descendantsNamed(shape, 'p', A_NS)) {
    const text = slideParagraphText(paragraph)

    if (!text) {
      continue
    }

    const properties = firstNamed(paragraph, 'pPr', A_NS)
    const level = Number(attrValue(properties, 'lvl') || '0') || 0
    const bullet = properties
      ? descendantsNamed(properties, 'buChar').length + descendantsNamed(properties, 'buAutoNum').length
      : 0

    if (isTitle) {
      title ||= text
      blocks.push(`<h2${shapeAttribute}>${escapeHtml(text)}</h2>`)
    } else if (bullet > 0 || level > 0) {
      blocks.push(
        `<p class="doc-bullet" style="padding-left:${level * 1.25}em"${shapeAttribute}>${escapeHtml(text)}</p>`
      )
    } else {
      blocks.push(`<p${shapeAttribute}>${escapeHtml(text)}</p>`)
    }
  }

  return title
}

/** Tables inside a slide's graphic frame, as plain read-only tables. */
function renderSlideFrame(frame: Element, blocks: string[]): void {
  const shapeAttribute = slideShapeAttribute(frame)
  const uri = descendantsNamed(frame, 'graphicData', A_NS)[0]?.getAttribute('uri') ?? ''

  // Keep the chart addressable without loading its external data or inflating its part.
  if (uri.endsWith('/chart') || uri.endsWith('/chartex')) {
    const name = descendantsNamed(frame, 'cNvPr')[0]?.getAttribute('name') || 'Chart'

    blocks.push(`<div class="doc-chart"${shapeAttribute} data-shape-kind="chart">${escapeHtml(name)}</div>`)

    return
  }

  for (const table of descendantsNamed(frame, 'tbl', A_NS)) {
    const rows = descendantsNamed(table, 'tr', A_NS).map(row => {
      const cells = descendantsNamed(row, 'tc', A_NS).map(
        cell => `<td>${escapeHtml(descendantsNamed(cell, 'p', A_NS).map(slideParagraphText).join('\n'))}</td>`
      )

      return `<tr>${cells.join('')}</tr>`
    })

    if (rows.length > 0) {
      blocks.push(`<table class="doc-table"${shapeAttribute} data-shape-kind="table"><tbody>${rows.join('')}</tbody></table>`)
    }
  }
}

/** Runs joined in order; `a:br` is a line break, not glue between two words. */
function slideParagraphText(paragraph: Element): string {
  let text = ''

  for (const child of childElements(paragraph)) {
    if (child.localName === 'br') {
      text += '\n'
    } else if (child.localName === 'r' || child.localName === 'fld') {
      text += descendantsNamed(child, 't', A_NS)
        .map(node => node.textContent ?? '')
        .join('')
    }
  }

  return text.trim()
}

/** Slide order is `ppt/presentation.xml`'s `sldIdLst`, not part-file numbering
 *  (reordering a deck in PowerPoint keeps `slide7.xml` as slide 2). Hidden or
 *  unlisted parts fall back to file order after the listed ones. */
function presentationOrder(zip: Record<string, Uint8Array>, slides: string[]): string[] {
  const byNumber = [...slides].sort((left, right) => slideNumber(left) - slideNumber(right))
  const source = zip['ppt/presentation.xml']

  if (!source) {
    return byNumber
  }

  const relationships = readRelationships(zip, 'ppt/_rels/presentation.xml.rels', 'ppt/presentation.xml')
  const presentation = parseXmlPart(strFromU8(source), 'ppt/presentation.xml')
  const listed = descendantsNamed(presentation.documentElement, 'sldId')
    .map(node => relationships.get(relAttribute(node, 'id')) ?? '')
    .filter(part => slides.includes(part))
  const seen = new Set(listed)

  return [...listed, ...byNumber.filter(part => !seen.has(part))]
}

function slideNumber(part: string): number {
  return Number(/(\d+)\.xml$/.exec(part)?.[1] ?? '0') || 0
}

// ---------------------------------------------------------------------------
// OpenDocument (.odt / .ods / .odp)
// ---------------------------------------------------------------------------

const ODF_OFFICE_NS = 'urn:oasis:names:tc:opendocument:xmlns:office:1.0'
const ODF_TEXT_NS = 'urn:oasis:names:tc:opendocument:xmlns:text:1.0'
const ODF_TABLE_NS = 'urn:oasis:names:tc:opendocument:xmlns:table:1.0'

/** Shared work cap for one ODF render. Repeat attributes are plain numbers, so a
 *  tiny `content.xml` can ask for millions of cells; every emitted cell and every
 *  character of cell markup is charged here, and any cut flips `truncated`. */
interface OdfBudget {
  cells: number
  chars: number
  truncated: boolean
}

const MAX_ODF_CELLS = MAX_SHEETS * MAX_SHEET_ROWS * MAX_SHEET_COLUMNS
const MAX_ODF_CELL_CHARS = 8 * 1024 * 1024
const MAX_ODF_SPACES = 256

function renderOpenDocument(zip: Record<string, Uint8Array>, ext: string): Omit<RenderedBody, 'anchors'> {
  const document = parseXmlPart(strFromU8(zip['content.xml']), 'content.xml')
  const body = descendantsNamed(document.documentElement, 'body', new Set([ODF_OFFICE_NS]))[0]

  if (!body) {
    throw new DocumentPreviewError('ODF package has no office:body part.')
  }

  const root = childElements(body)[0]

  if (!root) {
    return { html: '', truncated: false }
  }

  const budget: OdfBudget = { cells: MAX_ODF_CELLS, chars: MAX_ODF_CELL_CHARS, truncated: false }
  let html: string

  if (root.localName === 'spreadsheet') {
    html = renderOdfSpreadsheet(root, budget)
  } else if (root.localName === 'presentation') {
    html = renderOdfPresentation(root, budget)
  } else {
    const blocks: string[] = []
    collectOdfBlocks(root, blocks, ext, budget)
    html = blocks.join('')
  }

  return { html, truncated: budget.truncated || odfSpacesClipped.has(document) }
}

function collectOdfBlocks(container: Element, out: string[], ext: string, budget: OdfBudget): void {
  let listDepth = 0

  for (const child of childElements(container)) {
    switch (child.localName) {
      case 'h': {
        const level = Math.min(6, Math.max(1, Number(attrValue(child, 'outline-level') || '1') || 1))
        out.push(`<h${level}>${renderOdfText(child)}</h${level}>`)
        break
      }
      case 'p': {
        const text = renderOdfText(child)

        if (text.trim()) {
          out.push(`<p>${text}</p>`)
        }

        break
      }
      case 'list': {
        listDepth += 1
        const items: string[] = []

        for (const item of childElements(child)) {
          if (item.localName !== 'list-item') {
            continue
          }

          const inner: string[] = []
          collectOdfBlocks(item, inner, ext, budget)
          items.push(`<li>${inner.join('')}</li>`)
        }

        out.push(`<ul${listDepth > 1 ? ' class="doc-list-1"' : ''}>${items.join('')}</ul>`)
        break
      }
      case 'table': {
        out.push(renderOdfTable(child, ext, budget))
        break
      }
      default:
        if (child.localName !== 'table-of-content' && child.localName !== 'tracked-changes') {
          collectOdfBlocks(child, out, ext, budget)
        }
        break
    }
  }
}

/** `<text:s text:c="N"/>` expands to N spaces; a few bytes of markup could
 *  otherwise allocate hundreds of megabytes on the window's thread. Spaces
 *  already expanded are tracked per parsed `content.xml`. */
const odfSpacesUsed = new WeakMap<Document, number>()
const odfSpacesClipped = new WeakSet<Document>()

function odfSpaceCount(element: Element): number {
  const declared = Number(attrValue(element, 'c') || '1')
  const count = Number.isFinite(declared) && declared >= 1 ? Math.floor(declared) : 1
  const owner = element.ownerDocument
  const used = (odfSpacesUsed.get(owner) ?? 0) + count

  if (used > MAX_ODF_EXPANDED_SPACES) {
    throw new DocumentPreviewError(
      `This document expands past the ${MAX_ODF_EXPANDED_SPACES.toLocaleString('en-US')}-space inline preview limit.`,
      'too-large'
    )
  }

  odfSpacesUsed.set(owner, used)

  if (count > MAX_ODF_SPACES) {
    odfSpacesClipped.add(owner)
  }

  return Math.min(count, MAX_ODF_SPACES)
}

function renderOdfText(node: Element): string {
  const parts: string[] = []

  const walk = (element: Element) => {
    for (const node of Array.from(element.childNodes)) {
      if (node.nodeType === Node.TEXT_NODE) {
        parts.push(escapeHtml(node.nodeValue ?? ''))
        continue
      }

      if (node.nodeType !== Node.ELEMENT_NODE) {
        continue
      }

      const child = node as Element

      switch (child.localName) {
        case 's':
          parts.push(' '.repeat(odfSpaceCount(child)))
          break
        case 'tab':
          parts.push('<span class="doc-tab"></span>')
          break
        case 'line-break':
          parts.push('<br/>')
          break
        case 'span':
          parts.push(
            child.getAttributeNS(ODF_TEXT_NS, 'style-name')?.toLowerCase().includes('bold')
              ? `<strong>${renderOdfText(child)}</strong>`
              : renderOdfText(child)
          )
          break
        default:
          parts.push(renderOdfText(child))
          break
      }
    }
  }

  walk(node)

  return parts.join('')
}

/** Parses an ODF repeat/count attribute: a positive integer, at most `max`. */
function odfCount(raw: string, max: number): number {
  const value = Math.floor(Number(raw || '1'))

  return Number.isFinite(value) && value >= 1 ? Math.min(value, max) : 1
}

/** ODF row containers: header rows, plain row blocks and (nested) row groups. */
const ODF_ROW_CONTAINERS = new Set(['table-header-rows', 'table-rows', 'table-row-group'])

/** Every `table-row` of a table in document order, row groups flattened. */
function odfTableRows(container: Element, out: Element[] = []): Element[] {
  for (const child of childElements(container)) {
    if (child.localName === 'table-row') {
      out.push(child)
    } else if (ODF_ROW_CONTAINERS.has(child.localName)) {
      odfTableRows(child, out)
    }
  }

  return out
}

interface OdfCellMarkup {
  /** Rendered `<td>`, or '' for a cell with nothing to show. */
  td: string
}

interface OdfTableLayout {
  /** Logical (1-based) row number and its padded cells. */
  rows: Array<{ cells: string[]; number: number }>
}

const isOdfCell = (element: Element) => element.localName === 'table-cell' || element.localName === 'covered-table-cell'

/** Expands one row's repeated cells into at most `maxColumns` slots. Empty
 *  cells are only materialized when content follows them, so the 1000-wide
 *  trailing blank run LibreOffice writes costs nothing. */
function layOutOdfCells(
  row: Element,
  maxColumns: number,
  renderCell: (cell: Element) => OdfCellMarkup,
  budget: OdfBudget
): string[] {
  const cells: string[] = []
  const slots = childElements(row).filter(isOdfCell)
  let pendingBlank = 0

  for (const [position, cell] of slots.entries()) {
    const repeat = odfCount(attrValue(cell, 'number-columns-repeated'), Number.MAX_SAFE_INTEGER)
    const { td } = renderCell(cell)

    if (!td) {
      pendingBlank += repeat
      continue
    }

    if (cells.length + pendingBlank >= maxColumns) {
      budget.truncated = true

      return cells
    }

    cells.push(...Array.from({ length: pendingBlank }, () => '<td></td>'))
    pendingBlank = 0
    const room = maxColumns - cells.length
    cells.push(...Array.from({ length: Math.min(repeat, room) }, () => td))

    if (repeat > room) {
      budget.truncated = true
    }

    if (cells.length >= maxColumns) {
      // Later cells sit past the column cap; that is a cut only if one has content.
      if (slots.slice(position + 1).some(next => renderCell(next).td)) {
        budget.truncated = true
      }

      return cells
    }
  }

  return cells
}

/** Lays out an ODF table within `maxRows` x `maxColumns` and the shared budget:
 *  `number-rows-repeated` expands to real rows with real row numbers, grouped
 *  and header rows are included, blank runs only appear when content follows,
 *  and every row is padded to the widest one so columns stay aligned. */
function layOutOdfTable(
  table: Element,
  maxRows: number,
  maxColumns: number,
  renderCell: (cell: Element) => OdfCellMarkup,
  budget: OdfBudget
): OdfTableLayout {
  const rows: OdfTableLayout['rows'] = []
  let consumed = 0
  let pendingBlank = 0
  let width = 0

  // Charge one row against the cap; false means stop laying out.
  const emit = (cells: string[], number: number): boolean => {
    const nextWidth = Math.max(width, cells.length)
    const padding = odfPadding(nextWidth - cells.length)
    const cost = Math.max(1, cells.length + Number(Boolean(padding)))
    const chars = cells.reduce((sum, td) => sum + td.length, padding.length)
    const extra = nextWidth > width ? wideningCost(rows, width, nextWidth) : { cells: 0, chars: 0 }

    if (rows.length >= maxRows || budget.cells < cost + extra.cells || budget.chars < chars + extra.chars) {
      budget.truncated = true

      return false
    }

    budget.cells -= cost + extra.cells
    budget.chars -= chars + extra.chars
    width = nextWidth
    rows.push({ cells, number })

    return true
  }

  for (const row of odfTableRows(table)) {
    const repeat = odfCount(attrValue(row, 'number-rows-repeated'), Number.MAX_SAFE_INTEGER)
    const cells = layOutOdfCells(row, maxColumns, renderCell, budget)

    if (cells.length === 0) {
      pendingBlank += repeat
      consumed += repeat
      continue
    }

    for (let offset = pendingBlank; offset > 0; offset -= 1) {
      if (!emit([], consumed - offset + 1)) {
        return pad(rows, width)
      }
    }

    pendingBlank = 0

    for (let index = 0; index < repeat; index += 1) {
      if (!emit(cells, consumed + index + 1)) {
        return pad(rows, width)
      }
    }

    consumed += repeat
  }

  return pad(rows, width)
}

function odfPadding(missing: number): string {
  if (!missing) {
    return ''
  }
  return missing === 1 ? '<td></td>' : `<td colspan="${missing}"></td>`
}

// Width only grows, at most MAX_SHEET_COLUMNS times. Reserve the difference
// before accepting a wider row so a rejected row never changes earlier rows.
function wideningCost(rows: OdfTableLayout['rows'], width: number, nextWidth: number) {
  let cells = 0
  let chars = 0
  for (const row of rows) {
    const size = row.cells.length
    // Empty rows already reserved one cell in emit.
    if (size && size === width) {
      cells += 1
    }
    chars += odfPadding(nextWidth - size).length - odfPadding(width - size).length
  }
  return { cells, chars }
}

/** Pads short rows with one spanning blank cell, so columns line up at O(1) cost. */
function pad(rows: OdfTableLayout['rows'], width: number): OdfTableLayout {
  return {
    rows: rows.map(row => {
      const missing = width - row.cells.length

      return {
        cells: missing > 0 ? [...row.cells, odfPadding(missing)] : row.cells,
        number: row.number
      }
    })
  }
}

function renderOdfTable(table: Element, ext: string, budget: OdfBudget): string {
  const name = table.getAttributeNS(ODF_TABLE_NS, 'name') ?? ''
  const cache = new Map<Element, OdfCellMarkup>()

  const renderCell = (cell: Element): OdfCellMarkup => {
    let markup = cache.get(cell)

    if (!markup) {
      const blocks: string[] = []
      collectOdfBlocks(cell, blocks, ext, budget)
      const html = blocks.join('') || escapeHtml(cell.getAttributeNS(ODF_OFFICE_NS, 'value') ?? '')
      markup = { td: html ? `<td>${html}</td>` : '' }
      cache.set(cell, markup)
    }

    return markup
  }

  const { rows } = layOutOdfTable(table, Number.MAX_SAFE_INTEGER, MAX_SHEET_COLUMNS, renderCell, budget)
  const rendered = rows.map(row => `<tr>${row.cells.join('')}</tr>`)
  const caption = name ? `<caption>${escapeHtml(name)}</caption>` : ''

  return `<table class="doc-table">${caption}<tbody>${rendered.join('')}</tbody></table>`
}

const ODF_NUMERIC_TYPES = new Set(['currency', 'float', 'percentage'])

function renderOdfSheetCell(cell: Element): OdfCellMarkup {
  const value = cell.getAttributeNS(ODF_OFFICE_NS, 'value') ?? ''
  const text = descendantsNamed(cell, 'p', new Set([ODF_TEXT_NS]))
    .map(node => renderOdfText(node))
    .join(' ')
  const html = text || escapeHtml(value)

  if (!html) {
    return { td: '' }
  }

  return {
    td: ODF_NUMERIC_TYPES.has(cell.getAttributeNS(ODF_OFFICE_NS, 'value-type') ?? '')
      ? `<td class="doc-number">${html}</td>`
      : `<td>${html}</td>`
  }
}

function renderOdfSpreadsheet(root: Element, budget: OdfBudget): string {
  const out: string[] = []
  const tables = childElements(root).filter(child => child.localName === 'table')
  const cache = new Map<Element, OdfCellMarkup>()

  const renderCell = (cell: Element): OdfCellMarkup => {
    let markup = cache.get(cell)

    if (!markup) {
      markup = renderOdfSheetCell(cell)
      cache.set(cell, markup)
    }

    return markup
  }

  if (tables.length > MAX_SHEETS) {
    budget.truncated = true
  }

  for (const table of tables.slice(0, MAX_SHEETS)) {
    const name = escapeHtml(table.getAttributeNS(ODF_TABLE_NS, 'name') ?? 'Sheet')
    const { rows } = layOutOdfTable(table, MAX_SHEET_ROWS, MAX_SHEET_COLUMNS, renderCell, budget)
    const rendered = rows.map(row => `<tr><th class="doc-rownum">${row.number}</th>${row.cells.join('')}</tr>`)

    out.push(
      `<section class="doc-sheet"><h2>${name}</h2><table class="doc-table doc-spreadsheet"><tbody>${rendered.join('')}</tbody></table></section>`
    )
  }

  if (out.length === 0) {
    throw new DocumentPreviewError('This spreadsheet has no readable sheet.')
  }

  return out.join('')
}

function renderOdfPresentation(root: Element, budget: OdfBudget): string {
  const out: string[] = []
  const pages = childElements(root).filter(child => child.localName === 'page')

  if (pages.length > MAX_SLIDES) {
    budget.truncated = true
  }

  pages.slice(0, MAX_SLIDES).forEach((page, position) => {
    const name = page.getAttributeNS('urn:oasis:names:tc:opendocument:xmlns:drawing:1.0', 'name') ?? `#${position + 1}`
    const blocks: string[] = []
    collectOdfBlocks(page, blocks, '.odp', budget)

    out.push(
      `<section class="doc-slide"><div class="doc-slide-label">${escapeHtml(name)}</div>${blocks.join('')}</section>`
    )
  })

  return out.join('')
}

/** Stylesheet for the rendered fragment — scoped, tokenized, no page chrome. */
export const DOCUMENT_PREVIEW_CLASS = 'hermes-doc-preview'
