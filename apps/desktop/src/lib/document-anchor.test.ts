// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { sanitizeDocumentHtml } from '@/app/chat/right-rail/preview-document'

import {
  anchorFromDocumentElement,
  anchorFromDocumentRange,
  anchorFromPdfSelection,
  boundDocumentExcerpt,
  describeDocumentAnchor,
  DOCUMENT_EXCERPT_MAX_CHARS,
  documentAnchorKey,
  DocumentAnchorStaleError,
  documentPreviewSourceAttributes,
  fingerprintDocumentBytes,
  requireCurrentDocumentAnchors,
  resolveDocumentAnchor,
  revalidateDocumentAnchors
} from './document-anchor'
import { DOCUMENT_PREVIEW_CLASS, renderDocumentPreview } from './document-preview'

// Real python-docx / openpyxl / python-pptx / reportlab output, see
// __fixtures__/document-anchor/generate.py.
const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), '__fixtures__/document-anchor')
const fixture = (name: string) => new Uint8Array(readFileSync(join(FIXTURES, name)))
const SENTENCE = 'Margins improved after the pricing change.'

/** Mount a render the way the preview pane does: sanitized, root carrying its source. */
async function mount(name: string, bytes = fixture(name)): Promise<HTMLElement> {
  const path = `/work/${name.replace('-edited', '')}`
  const root = document.createElement('div')
  const fingerprint = await fingerprintDocumentBytes(bytes)

  root.className = DOCUMENT_PREVIEW_CLASS

  for (const [key, value] of Object.entries(documentPreviewSourceAttributes({ fingerprint, path }))) {
    root.setAttribute(key, value)
  }

  root.innerHTML = sanitizeDocumentHtml(renderDocumentPreview(bytes, path).html)
  document.body.replaceChildren(root)

  return root
}

function selectText(element: Element, text: string): Range {
  const node = Array.from(element.childNodes).find(child => child.nodeType === 3 && child.textContent?.includes(text))

  if (!node) {
    throw new Error(`no text node with ${text}`)
  }

  const start = node.textContent!.indexOf(text)
  const range = document.createRange()

  range.setStart(node, start)
  range.setEnd(node, start + text.length)

  return range
}

const readerFor = (files: Record<string, Uint8Array | null>) => async (path: string) => files[path] ?? null

describe('document selection anchors on real files', () => {
  it('pins the second of two identical sentences and refuses it once the bytes change', async () => {
    const root = await mount('report.docx')
    const matches = Array.from(root.querySelectorAll('[data-anchor^="p"]')).filter(
      node => node.textContent === SENTENCE
    )

    expect(matches.map(node => node.getAttribute('data-anchor'))).toEqual(['p2', 'p4'])

    const anchor = anchorFromDocumentRange(selectText(matches[1], 'pricing change'))!

    expect(anchor.location).toEqual({ anchorId: 'p4', end: 41, kind: 'block', start: 27 })
    expect(anchor.occurrence).toEqual({ index: 2, total: 2 })
    expect(anchor.excerpt).toBe('pricing change')
    expect(anchor.intent).toBe('edit')
    expect(describeDocumentAnchor(anchor)).toContain('2nd of 2 matches')

    // Same bytes, fresh render: the anchor resolves to the second paragraph, not the first.
    const again = await mount('report.docx')

    expect(resolveDocumentAnchor(again, anchor)?.getAttribute('data-anchor')).toBe('p4')

    // Unchanged on disk: the send gate passes.
    const original = fixture('report.docx')

    await expect(requireCurrentDocumentAnchors([anchor], readerFor({ '/work/report.docx': original }))).resolves.toBe(
      undefined
    )

    // The first sentence was edited on disk (same paragraph count): refused, never re-guessed.
    const edited = fixture('report-edited.docx')
    const [check] = await revalidateDocumentAnchors([anchor], readerFor({ '/work/report.docx': edited }))

    expect(check.status).toBe('changed')
    await expect(
      requireCurrentDocumentAnchors([anchor], readerFor({ '/work/report.docx': edited }))
    ).rejects.toBeInstanceOf(DocumentAnchorStaleError)
    expect(resolveDocumentAnchor(await mount('report-edited.docx', edited), anchor)).toBeNull()

    // Deleted or unreadable: refused too.
    const [missing] = await revalidateDocumentAnchors([anchor], readerFor({}))

    expect(missing.status).toBe('unreadable')
  })

  it('turns a drag across cells into a sheet range and keeps it on its sheet', async () => {
    const root = await mount('forecast.xlsx')
    const from = root.querySelector('[data-anchor="sheet1"] [data-cell="B2"]')!
    const to = root.querySelector('[data-anchor="sheet1"] [data-cell="C3"]')!
    const range = document.createRange()

    range.setStart(from.firstChild!, 0)
    range.setEnd(to.firstChild!, 1)

    const anchor = anchorFromDocumentRange(range)!

    expect(anchor.location).toEqual({ anchorId: 'sheet1', kind: 'range', range: 'B2:C3', sheetName: 'Forecast' })
    // Only the rectangle's cells, kept apart: not the row number or A3 the drag's text
    // order passes through, and not the cells glued into one token ("10123APAC89").
    expect(anchor.excerpt).toBe('10 12 8 9')
    range.setEnd(from.firstChild!, 1)
    const partial = anchorFromDocumentRange(range)!

    expect(partial.excerpt).toBe('10')
    expect(partial.occurrence).toEqual({ index: 1, total: 1 })
    expect(documentAnchorKey(partial)).toBe(documentAnchorKey(anchorFromDocumentElement(from)!))
    expect(resolveDocumentAnchor(root, anchor)?.getAttribute('data-anchor')).toBe('sheet1')
    expect(anchorFromDocumentElement(from)?.location).toMatchObject({ kind: 'range', range: 'B2' })
  })

  it('counts only normalized cells, not empty coordinates or unrelated drag text', async () => {
    const root = await mount('forecast.xlsx')
    const sheet = root.querySelector('[data-anchor="sheet1"]')!
    const select = (first: string, last: string) => {
      const cells = ['A1', 'B1', 'A900'].map((address, i) => {
        const cell = document.createElement('span')

        cell.dataset.cell = address
        cell.textContent = [first, 'unrelated', last][i]
        return cell
      })

      sheet.replaceChildren(...cells)
      const range = document.createRange()

      range.setStart(cells[0], 0)
      range.setEnd(cells[2], 1)
      return anchorFromDocumentRange(range)
    }

    expect(select('first', ' last ')).toMatchObject({ excerpt: 'first last', excerptLength: 10 })
    expect(select(' ', ' ')).toBeNull()
    const clipped = select('a'.repeat(DOCUMENT_EXCERPT_MAX_CHARS), 'tail')!

    expect(clipped.excerpt.endsWith('…')).toBe(true)
    expect(clipped.excerptLength).toBe(DOCUMENT_EXCERPT_MAX_CHARS + 5)
    const prefix = 'a'.repeat(DOCUMENT_EXCERPT_MAX_CHARS - 2)
    const exact = `${prefix}😀`

    expect(select(exact, ' ')?.excerpt).toBe(exact)
    expect(select(exact, 'tail')?.excerpt).toBe(`${prefix}…`)
    expect(boundDocumentExcerpt(`${exact} tail`)).toBe(`${prefix}…`)
  })

  it('keeps a chart linked to its slide and shape, and a slide sentence to its shape offsets', async () => {
    const root = await mount('charts.pptx')
    const chart = root.querySelector('[data-shape-kind="chart"]')!

    expect(chart.textContent).toBe('Revenue chart')

    const chartAnchor = anchorFromDocumentElement(chart)!

    expect(chartAnchor.location).toMatchObject({
      anchorId: 'slide1',
      kind: 'shape',
      shapeId: chart.getAttribute('data-shape-id'),
      shapeKind: 'chart',
      slidePart: 'ppt/slides/slide1.xml'
    })
    expect(resolveDocumentAnchor(root, chartAnchor)).toBe(chart)
    expect(describeDocumentAnchor(chartAnchor)).toContain('slide 1 chart shape')

    const body = Array.from(root.querySelectorAll('[data-anchor="slide2"] [data-shape-id]')).find(
      node => node.textContent === SENTENCE
    )!
    const textAnchor = anchorFromDocumentRange(selectText(body, 'improved'))!

    expect(textAnchor.location).toMatchObject({ anchorId: 'slide2', end: 16, kind: 'shape', start: 8 })
    expect(resolveDocumentAnchor(root, textAnchor)).toBe(body)
  })

  it('anchors a PDF page as an annotation request by default, on the real bytes', async () => {
    const bytes = fixture('brief.pdf')
    const source = { fingerprint: await fingerprintDocumentBytes(bytes), path: '/work/brief.pdf' }
    const anchor = anchorFromPdfSelection(source, { occurrence: { index: 2, total: 2 }, page: 2, text: SENTENCE })!

    expect(anchor.intent).toBe('annotate')
    expect(anchor.location).toEqual({ kind: 'pdf-page', page: 2 })
    expect(describeDocumentAnchor(anchor)).toContain('annotate only')
    expect(anchorFromPdfSelection(source, { page: 2, text: SENTENCE }, { intent: 'edit' })?.intent).toBe('edit')

    const changed = bytes.slice()

    changed[changed.length - 2] ^= 1
    expect((await revalidateDocumentAnchors([anchor], readerFor({ '/work/brief.pdf': changed })))[0].status).toBe(
      'changed'
    )
  })

  it('bounds the excerpt and refuses selections that cross objects', async () => {
    const root = await mount('report.docx')
    const anchor = anchorFromDocumentElement(root.querySelector('[data-anchor="p3"]')!)!

    expect(anchor.excerpt).toBe('Support costs stayed flat.')

    const long = anchorFromPdfSelection(
      { fingerprint: anchor.fingerprint, path: '/work/x.pdf' },
      { page: 1, text: 'word '.repeat(1000) }
    )!

    expect(long.excerpt.length).toBe(DOCUMENT_EXCERPT_MAX_CHARS)
    expect(long.excerptLength).toBe(5000)
    expect(describeDocumentAnchor(long)).toContain('excerpt clipped')

    const across = document.createRange()

    across.setStart(root.querySelector('[data-anchor="p2"]')!.firstChild!, 0)
    across.setEnd(root.querySelector('[data-anchor="p3"]')!.firstChild!, 3)
    expect(anchorFromDocumentRange(across)).toBeNull()
  })
})
