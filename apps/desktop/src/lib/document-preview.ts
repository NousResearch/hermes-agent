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

export interface DocumentPreviewRender {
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

  constructor(reason: string) {
    super(reason)
    this.name = 'DocumentPreviewError'
    this.reason = reason
  }
}

export function renderDocumentPreview(bytes: Uint8Array, path: string): DocumentPreviewRender {
  const ext = documentPreviewExtension(path)

  if (LEGACY_DOCUMENT_EXTENSIONS.has(ext)) {
    throw new DocumentPreviewError(
      `Legacy ${ext} (Office 97-2003) files are not XML — open the file in its editor or save it as ${legacySibling(ext)}.`
    )
  }

  if (!DOCUMENT_EXTENSIONS.has(ext)) {
    throw new DocumentPreviewError(`No inline renderer for ${ext || 'this file type'}.`)
  }

  let zip: Record<string, Uint8Array>

  try {
    zip = unzipSync(bytes, {
      filter: file =>
        !file.name.endsWith('/') &&
        (file.name === '[Content_Types].xml' ||
          file.name === 'content.xml' ||
          file.name === 'word/document.xml' ||
          file.name === 'word/_rels/document.xml.rels' ||
          file.name === 'word/styles.xml' ||
          file.name === 'xl/workbook.xml' ||
          file.name === 'xl/_rels/workbook.xml.rels' ||
          file.name === 'xl/sharedStrings.xml' ||
          file.name === 'xl/styles.xml' ||
          /^word\/media\//.test(file.name) ||
          /^xl\/worksheets\/[^/]+\.xml$/.test(file.name) ||
          /^ppt\/slides\/[^/]+\.xml$/.test(file.name))
    })
  } catch {
    throw new DocumentPreviewError(
      `${ext.toUpperCase()} container is not a readable ZIP archive — the file may be corrupt or password-protected.`
    )
  }

  if (typeof zip['content.xml'] !== 'undefined') {
    return renderOpenDocument(zip, ext)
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
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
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

  return Array.from(parent.getElementsByTagNameNS('*', name)).filter(
    node => !ns || ns.has(node.namespaceURI ?? '')
  )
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
  images: Map<string, string>
  imageBudget: number
}

function renderWordDocument(zip: Record<string, Uint8Array>): DocumentPreviewRender {
  const source = zip['word/document.xml']

  if (!source) {
    throw new DocumentPreviewError('DOCX has no word/document.xml part.')
  }

  const document = parseXmlPart(strFromU8(source), 'word/document.xml')
  const body = firstNamed(document.documentElement, 'body', W_NS) ?? document.documentElement
  const context: DocxContext = {
    imageBudget: MAX_IMAGES_BYTES,
    images: docxImages(zip)
  }
  const blocks = renderDocxBlocks(body, context)

  return { html: blocks, truncated: false }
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

    if (!bytes || bytes.byteLength > MAX_IMAGE_BYTES) {
      continue
    }

    images.set(id, `data:${mime};base64,${toBase64(bytes)}`)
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

    out.push(
      `<ul${list.level > 0 ? ` class="doc-list-${Math.min(list.level, 3)}"` : ''}>${list.items.join('')}</ul>`
    )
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
      list.items.push(`<li>${renderDocxParagraphBody(child, context)}</li>`)
      continue
    }

    flushList()
    out.push(renderDocxParagraph(child, context))
  }

  flushList()

  return out.filter(Boolean).join('')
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

  if (!body.trim() && !body.includes('<img')) {
    return '<p class="doc-empty"></p>'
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
    return `<h${level}${classAttribute}${style}>${body}</h${level}>`
  }

  return `<p${classAttribute}${style}>${body}</p>`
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

  const dataUrl = context.images.get(relId)

  if (!dataUrl || context.imageBudget <= 0) {
    return ''
  }

  context.imageBudget -= Math.floor((dataUrl.length * 3) / 4)

  return `<img class="doc-image" alt="" src="${dataUrl}"/>`
}

function renderDocxTable(table: Element, context: DocxContext): string {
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

  return `<table class="doc-table">${thead}<tbody>${body.join('')}</tbody></table>`
}

// ---------------------------------------------------------------------------
// SpreadsheetML (.xlsx / .xlsm)
// ---------------------------------------------------------------------------

interface SpreadsheetStyles {
  /** cellXfs order → numFmtId, so a cell's `s` attribute resolves to a format. */
  formats: number[]
  customFormats: Map<number, string>
}

const BUILTIN_DATE_FORMAT_IDS = new Set([
  14, 15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 45, 46, 47, 50, 51, 52, 53, 54, 55, 56,
  57, 58
])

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

function isDateFormat(formatId: number, styles: SpreadsheetStyles): boolean {
  if (BUILTIN_DATE_FORMAT_IDS.has(formatId)) {
    return true
  }

  const code = styles.customFormats.get(formatId)

  if (!code) {
    return false
  }

  // Drop literals and locale blocks: only the token region decides.
  const tokens = code.replace(/"[^"]*"/g, '').replace(/\[[^\]]*\]/g, '')

  return /[ymdhs]/i.test(tokens) && !/[#0]/.test(tokens.replace(/[ymdhs]/gi, ''))
}

function excelSerial(value: number): string {
  if (!Number.isFinite(value)) {
    return ''
  }

  const days = value - 25569
  const date = new Date(Math.round(days * 86400000))

  if (Number.isNaN(date.getTime())) {
    return String(value)
  }

  const pad = (input: number) => String(input).padStart(2, '0')
  const day = `${date.getUTCFullYear()}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())}`
  const fraction = Math.abs(days - Math.floor(days))

  if (fraction < 1 / 86400) {
    return day
  }

  return `${day} ${pad(date.getUTCHours())}:${pad(date.getUTCMinutes())}`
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

function renderSpreadsheet(zip: Record<string, Uint8Array>): DocumentPreviewRender {
  const workbookSource = zip['xl/workbook.xml']

  if (!workbookSource) {
    throw new DocumentPreviewError('XLSX has no xl/workbook.xml part.')
  }

  const workbook = parseXmlPart(strFromU8(workbookSource), 'xl/workbook.xml')
  const relationships = readRelationships(zip, 'xl/_rels/workbook.xml.rels', 'xl/workbook.xml')
  const sharedStrings = readSharedStrings(zip)
  const styles = readSpreadsheetStyles(zip)
  const sheets = descendantsNamed(workbook.documentElement, 'sheet')
  const out: string[] = []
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
      const values: Array<{ html: string; numeric: boolean }> = []

      for (const cell of cells) {
        const index = columnIndex(cell.getAttribute('r') ?? '')

        if (index >= MAX_SHEET_COLUMNS) {
          truncated = true
          continue
        }

        columns = Math.max(columns, index + 1)
        values[index] = renderCell(cell, sharedStrings, styles)
      }

      const rowNumber = escapeHtml(row.getAttribute('r') ?? '')
      const cellsHtml = Array.from({ length: Math.max(columns, values.length) }, (_, index) => {
        const value = values[index]

        if (!value) {
          return '<td></td>'
        }

        return value.numeric ? `<td class="doc-number">${value.html}</td>` : `<td>${value.html}</td>`
      })

      rendered.push(`<tr><th class="doc-rownum">${rowNumber}</th>${cellsHtml.join('')}</tr>`)
    }

    if (rows.length > MAX_SHEET_ROWS) {
      truncated = true
    }

    out.push(
      `<section class="doc-sheet"><h2>${name}</h2><table class="doc-table doc-spreadsheet"><tbody>${rendered.join('')}</tbody></table></section>`
    )
  }

  if (sheets.length > MAX_SHEETS) {
    truncated = true
  }

  if (out.length === 0) {
    throw new DocumentPreviewError('This workbook has no readable worksheet.')
  }

  return { html: out.join(''), truncated }
}

function renderCell(
  cell: Element,
  sharedStrings: string[],
  styles: SpreadsheetStyles
): { html: string; numeric: boolean } {
  const type = cell.getAttribute('t') ?? ''
  const raw = descendantsNamed(cell, 'v')[0]?.textContent ?? ''

  if (type === 's') {
    return { html: escapeHtml(sharedStrings[Number(raw)] ?? ''), numeric: false }
  }

  if (type === 'inlineStr') {
    const text = descendantsNamed(cell, 't')
      .map(node => node.textContent ?? '')
      .join('')

    return { html: escapeHtml(text), numeric: false }
  }

  if (type === 'b') {
    return { html: raw === '1' ? 'TRUE' : raw === '0' ? 'FALSE' : escapeHtml(raw), numeric: false }
  }

  if (raw === '') {
    return { html: '', numeric: false }
  }

  const styleIndex = Number(cell.getAttribute('s') ?? '-1')

  if (Number.isInteger(styleIndex) && styleIndex >= 0 && styleIndex < styles.formats.length) {
    if (isDateFormat(styles.formats[styleIndex], styles)) {
      const serial = Number(raw)

      if (Number.isFinite(serial)) {
        return { html: escapeHtml(excelSerial(serial)), numeric: true }
      }
    }
  }

  // Raw stored digits: an accountant wants the exact figure, not a rounded or
  // locale-reformatted string.
  const numeric = Number(raw)

  if (Number.isFinite(numeric) && raw.trim() !== '') {
    return { html: escapeHtml(raw), numeric: true }
  }

  return { html: escapeHtml(raw), numeric: false }
}

// ---------------------------------------------------------------------------
// PresentationML (.pptx)
// ---------------------------------------------------------------------------

function renderPresentation(zip: Record<string, Uint8Array>, slides: string[]): DocumentPreviewRender {
  const ordered = [...slides].sort((left, right) => slideNumber(left) - slideNumber(right))
  const out: string[] = []
  let truncated = false

  for (const part of ordered.slice(0, MAX_SLIDES)) {
    const document = parseXmlPart(strFromU8(zip[part]), part)
    const index = slideNumber(part)
    const blocks: string[] = []

    for (const shape of descendantsNamed(document.documentElement, 'sp')) {
      const placeholder = descendantsNamed(shape, 'ph')[0]
      const placeholderType = (placeholder?.getAttribute('type') ?? '').toLowerCase()
      const isTitle = placeholderType === 'title' || placeholderType === 'ctrtitle'
      const paragraphs = descendantsNamed(shape, 'p', A_NS)

      for (const paragraph of paragraphs) {
        const text = descendantsNamed(paragraph, 't', A_NS)
          .map(node => node.textContent ?? '')
          .join('')
          .trim()

        if (!text) {
          continue
        }

        const properties = firstNamed(paragraph, 'pPr', A_NS)
        const level = Number(attrValue(properties, 'lvl') || '0') || 0
        const bullet = properties ? descendantsNamed(properties, 'buChar').length + descendantsNamed(properties, 'buAutoNum').length : 0

        if (isTitle) {
          blocks.push(`<h2>${escapeHtml(text)}</h2>`)
        } else if (bullet > 0 || level > 0) {
          blocks.push(`<p class="doc-bullet" style="padding-left:${level * 1.25}em">${escapeHtml(text)}</p>`)
        } else {
          blocks.push(`<p>${escapeHtml(text)}</p>`)
        }
      }

      for (const table of descendantsNamed(shape, 'tbl', A_NS)) {
        const rows = descendantsNamed(table, 'tr', A_NS).map(row => {
          const cells = descendantsNamed(row, 'tc', A_NS).map(cell =>
            `<td>${escapeHtml(
              descendantsNamed(cell, 't', A_NS)
                .map(node => node.textContent ?? '')
                .join('')
            )}</td>`
          )

          return `<tr>${cells.join('')}</tr>`
        })

        if (rows.length > 0) {
          blocks.push(`<table class="doc-table"><tbody>${rows.join('')}</tbody></table>`)
        }
      }
    }

    out.push(
      `<section class="doc-slide"><div class="doc-slide-label">#${index}</div>${blocks.join('') || '<p class="doc-empty"></p>'}</section>`
    )
  }

  if (ordered.length > MAX_SLIDES) {
    truncated = true
  }

  return { html: out.join(''), truncated }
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

function renderOpenDocument(zip: Record<string, Uint8Array>, ext: string): DocumentPreviewRender {
  const document = parseXmlPart(strFromU8(zip['content.xml']), 'content.xml')
  const body = descendantsNamed(document.documentElement, 'body', new Set([ODF_OFFICE_NS]))[0]

  if (!body) {
    throw new DocumentPreviewError('ODF package has no office:body part.')
  }

  const root = childElements(body)[0]

  if (!root) {
    return { html: '', truncated: false }
  }

  if (root.localName === 'spreadsheet') {
    return { html: renderOdfSpreadsheet(root), truncated: false }
  }

  if (root.localName === 'presentation') {
    return { html: renderOdfPresentation(root), truncated: false }
  }

  const blocks: string[] = []
  collectOdfBlocks(root, blocks, ext)

  return { html: blocks.join(''), truncated: false }
}

function collectOdfBlocks(container: Element, out: string[], ext: string): void {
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
          collectOdfBlocks(item, inner, ext)
          items.push(`<li>${inner.join('')}</li>`)
        }

        out.push(`<ul${listDepth > 1 ? ' class="doc-list-1"' : ''}>${items.join('')}</ul>`)
        break
      }
      case 'table': {
        out.push(renderOdfTable(child, ext))
        break
      }
      default:
        if (child.localName !== 'table-of-content' && child.localName !== 'tracked-changes') {
          collectOdfBlocks(child, out, ext)
        }
        break
    }
  }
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
          parts.push(' '.repeat(Number(attrValue(child, 'c') || '1') || 1))
          break
        case 'tab':
          parts.push('<span class="doc-tab"></span>')
          break
        case 'line-break':
          parts.push('<br/>')
          break
        case 'span':
          parts.push(
            child.getAttributeNS(ODF_TEXT_NS, 'style-name')?.toLowerCase().includes('bold') ? `<strong>${renderOdfText(child)}</strong>` : renderOdfText(child)
          )
          break
        case 'a':
        case 'note':
        case 'ruby':
        case 'meta':
        case 'bookmark':
          parts.push(renderOdfText(child))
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

function renderOdfTable(table: Element, ext: string): string {
  const name = table.getAttributeNS(ODF_TABLE_NS, 'name') ?? ''
  const rows = childElements(table).filter(child => child.localName === 'table-row')
  const rendered = rows.map(row => {
    const cells: string[] = []

    for (const cell of childElements(row)) {
      if (cell.localName !== 'table-cell' && cell.localName !== 'covered-table-cell') {
        continue
      }

      const repeat = Math.min(64, Number(attrValue(cell, 'number-columns-repeated') || '1') || 1)
      const blocks: string[] = []
      collectOdfBlocks(cell, blocks, ext)
      const html = blocks.join('') || escapeHtml(cell.getAttributeNS(ODF_OFFICE_NS, 'value') ?? '')

      for (let index = 0; index < repeat; index += 1) {
        cells.push(`<td>${html}</td>`)
      }
    }

    return `<tr>${cells.join('')}</tr>`
  })

  const caption = name ? `<caption>${escapeHtml(name)}</caption>` : ''

  return `<table class="doc-table">${caption}<tbody>${rendered.join('')}</tbody></table>`
}

function renderOdfSpreadsheet(root: Element): string {
  const out: string[] = []

  for (const table of childElements(root)) {
    if (table.localName !== 'table') {
      continue
    }

    const name = escapeHtml(table.getAttributeNS(ODF_TABLE_NS, 'name') ?? 'Sheet')
    const rows = childElements(table).filter(child => child.localName === 'table-row')
    const rendered = rows.slice(0, MAX_SHEET_ROWS).map((row, index) => {
      const cells: string[] = []

      for (const cell of childElements(row)) {
        if (cell.localName !== 'table-cell' && cell.localName !== 'covered-table-cell') {
          continue
        }

        const repeat = Math.min(MAX_SHEET_COLUMNS, Number(attrValue(cell, 'number-columns-repeated') || '1') || 1)
        const valueType = cell.getAttributeNS(ODF_OFFICE_NS, 'value-type') ?? ''
        const value = cell.getAttributeNS(ODF_OFFICE_NS, 'value') ?? ''
        const text = descendantsNamed(cell, 'p', new Set([ODF_TEXT_NS]))
          .map(node => renderOdfText(node))
          .join(' ')
        const html = (text || value) !== '' ? text || escapeHtml(value) : ''

        for (let repeatIndex = 0; repeatIndex < repeat; repeatIndex += 1) {
          cells.push(valueType === 'float' || valueType === 'currency' || valueType === 'percentage' ? `<td class="doc-number">${html}</td>` : `<td>${html}</td>`)
        }
      }

      return `<tr><th class="doc-rownum">${index + 1}</th>${cells.join('')}</tr>`
    })

    out.push(`<section class="doc-sheet"><h2>${name}</h2><table class="doc-table doc-spreadsheet"><tbody>${rendered.join('')}</tbody></table></section>`)
  }

  if (out.length === 0) {
    throw new DocumentPreviewError('This spreadsheet has no readable sheet.')
  }

  return out.join('')
}

function renderOdfPresentation(root: Element): string {
  const out: string[] = []
  let index = 0

  for (const page of childElements(root)) {
    if (page.localName !== 'page') {
      continue
    }

    index += 1
    const name = page.getAttributeNS('urn:oasis:names:tc:opendocument:xmlns:drawing:1.0', 'name') ?? `#${index}`
    const blocks: string[] = []
    collectOdfBlocks(page, blocks, '.odp')

    out.push(`<section class="doc-slide"><div class="doc-slide-label">${escapeHtml(name)}</div>${blocks.join('')}</section>`)
  }

  return out.join('')
}

/** Stylesheet for the rendered fragment — scoped, tokenized, no page chrome. */
export const DOCUMENT_PREVIEW_CLASS = 'hermes-doc-preview'
