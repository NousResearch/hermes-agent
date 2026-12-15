// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { sanitizeDocumentHtml } from '@/app/chat/right-rail/preview-document'

import { DOCUMENT_PREVIEW_MAX_BYTES, DocumentPreviewError, renderDocumentPreview } from './document-preview'

// Real python-docx / openpyxl / python-pptx output (see __fixtures__/document-preview/generate.py),
// carrying the active content a macro-enabled or hostile file has: a VBA part, an OLE embedding,
// external hyperlink + linked-picture relationships, a reordered slide list, and one file
// encrypted with Office's own Agile scheme.
const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), '__fixtures__/document-preview')
const fixture = (name: string) => new Uint8Array(readFileSync(join(FIXTURES, name)))

function mount(html: string): HTMLElement {
  const host = document.createElement('div')
  host.innerHTML = sanitizeDocumentHtml(html)

  return host
}

function failureOf(run: () => unknown): DocumentPreviewError {
  try {
    run()
  } catch (error) {
    if (error instanceof DocumentPreviewError) {
      return error
    }

    throw error
  }

  throw new Error('expected a DocumentPreviewError')
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('document preview on real Office files, network blocked', () => {
  it('renders DOCX, XLSM and PPTX locally with stable anchors and nothing remote or active', () => {
    const network = vi.fn(() => {
      throw new Error('network is blocked in this test')
    })

    vi.stubGlobal('fetch', network)
    vi.stubGlobal('XMLHttpRequest', network)

    const word = renderDocumentPreview(fixture('quarterly-review.docx'), '/work/quarterly-review.docx')
    const sheet = renderDocumentPreview(fixture('budget.xlsm'), '/work/budget.xlsm')
    const deck = renderDocumentPreview(fixture('roadmap.pptx'), '/work/roadmap.pptx')

    // Word: the two identical sentences keep distinct paragraph anchors.
    const wordDom = mount(word.html)
    const same = Array.from(wordDom.querySelectorAll('[data-anchor^="p"]')).filter(
      node => node.textContent === 'Revenue grew in every region.'
    )

    expect(same.map(node => node.getAttribute('data-anchor'))).toEqual(['p2', 'p3'])
    expect(wordDom.querySelector('h1')?.textContent).toBe('Quarterly review')
    expect(wordDom.querySelector('table[data-anchor="t1"]')?.textContent).toContain('EMEA')
    expect(wordDom.textContent).toContain('the dashboard <script>alert(1)</script>')
    expect(word.activeContent).toEqual({ embeddedObjects: 0, externalLinks: 2, macros: false })
    expect(word.anchors.filter(anchor => anchor.kind === 'table')).toEqual([
      { id: 't1', kind: 'table', label: 'Table 1' }
    ])

    // Excel: sheets and cells are addressable; date and quoted-literal formats resolve.
    const sheetDom = mount(sheet.html)

    expect(sheet.anchors.map(anchor => [anchor.id, anchor.label])).toEqual([
      ['sheet1', 'Budget'],
      ['sheet2', 'Notes']
    ])
    expect(sheetDom.querySelector('[data-anchor="sheet1"] [data-cell="B2"]')?.textContent).toBe('2026-12-09')
    expect(sheetDom.querySelector('[data-anchor="sheet1"] [data-cell="C2"]')?.textContent).toBe('42')
    expect(sheetDom.querySelector('[data-anchor="sheet2"]')?.getAttribute('data-sheet-name')).toBe('Notes')
    expect(sheet.activeContent.macros).toBe(true)

    // PowerPoint: deck order follows presentation.xml, not slideN.xml numbering.
    const deckDom = mount(deck.html)

    expect(deck.anchors.map(anchor => anchor.label)).toEqual(['Intro', 'Wrap-up', 'Plan'])
    expect(deckDom.querySelector('[data-anchor="slide2"]')?.getAttribute('data-slide-part')).toBe(
      'ppt/slides/slide3.xml'
    )
    expect(deckDom.querySelector('[data-anchor="slide2"] table')?.textContent).toContain('Ana')
    expect(deckDom.querySelector('[data-anchor="slide3"]')?.textContent).toContain('First line\nSecond line')
    expect(deckDom.querySelector('[data-anchor="slide1"] [data-shape-id]')).not.toBeNull()
    expect(deck.activeContent).toEqual({ embeddedObjects: 1, externalLinks: 0, macros: false })

    // Nothing in any rendered tree can reach the network or run code.
    for (const dom of [wordDom, sheetDom, deckDom]) {
      expect(dom.querySelectorAll('script, iframe, object, embed, link, a, form').length).toBe(0)

      for (const node of Array.from(dom.querySelectorAll('[src], [href]'))) {
        expect(node.getAttribute('src') ?? node.getAttribute('href') ?? '').toMatch(/^data:image\//)
      }

      expect(dom.innerHTML).not.toContain('example.invalid')
    }

    expect(network).not.toHaveBeenCalled()
  })

  it('answers encrypted and oversized inputs with an explicit fallback, never a parse attempt', () => {
    const encrypted = failureOf(() => renderDocumentPreview(fixture('protected.docx'), '/work/protected.docx'))
    const oversized = failureOf(() =>
      renderDocumentPreview(new Uint8Array(DOCUMENT_PREVIEW_MAX_BYTES + 1), '/work/huge.xlsx')
    )

    expect(encrypted.failure).toBe('encrypted')
    expect(encrypted.reason).toContain('password-protected')
    expect(oversized.failure).toBe('too-large')
  })
})
