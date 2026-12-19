// @vitest-environment jsdom
import { strToU8, zipSync } from 'fflate'
import { describe, expect, it } from 'vitest'

import {
  DocumentPreviewError,
  documentPreviewFailureOf,
  isDocumentPreviewPath,
  renderDocumentPreview
} from '@/lib/document-preview'

const W_HEAD = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
const W_REL_HEAD = `xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" ${W_HEAD}`

function docx(body: string, extra: Record<string, string | Uint8Array> = {}) {
  const parts: Record<string, Uint8Array> = {
    'word/document.xml': strToU8(
      `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document ${W_REL_HEAD}><w:body>${body}</w:body></w:document>`
    )
  }

  for (const [name, content] of Object.entries(extra)) {
    parts[name] = typeof content === 'string' ? strToU8(content) : content
  }

  return zipSync(parts)
}

/** Markup shape without the stable `data-*` anchor handles. */
const withoutAnchors = (html: string) => html.replace(/ data-[a-z-]+="[^"]*"/g, '')

describe('isDocumentPreviewPath', () => {
  it('claims Office and ODF containers, including legacy OLE files', () => {
    expect(isDocumentPreviewPath('C:\\plans\\audit.docx')).toBe(true)
    expect(isDocumentPreviewPath('/tmp/budget.xlsx')).toBe(true)
    expect(isDocumentPreviewPath('/tmp/deck.pptx')).toBe(true)
    expect(isDocumentPreviewPath('/tmp/contrat.odt')).toBe(true)
    expect(isDocumentPreviewPath('/tmp/old.doc')).toBe(true)
    expect(isDocumentPreviewPath('/tmp/notes.md')).toBe(false)
    expect(isDocumentPreviewPath('/tmp/photo.png')).toBe(false)
  })
})

describe('renderDocumentPreview — docx', () => {
  it('renders headings, formatted runs, lists and tables', () => {
    const html = renderDocumentPreview(
      docx(`
        <w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Plan d'action</w:t></w:r></w:p>
        <w:p><w:r><w:t xml:space="preserve">Bonjour </w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t>monde</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/></w:numPr></w:pPr><w:r><w:t>un</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/></w:numPr></w:pPr><w:r><w:t>deux</w:t></w:r></w:p>
        <w:tbl>
          <w:tr><w:tc><w:p><w:r><w:t>Recommandation</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Échéance</w:t></w:r></w:p></w:tc></w:tr>
          <w:tr><w:tc><w:p><w:r><w:t>Clôture</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>2027-06-30</w:t></w:r></w:p></w:tc></w:tr>
        </w:tbl>`),
      '/tmp/plan.docx'
    )

    expect(html.truncated).toBe(false)
    expect(withoutAnchors(html.html)).toContain("<h2>Plan d'action</h2>")
    expect(withoutAnchors(html.html)).toContain('Bonjour <strong>monde</strong>')
    expect(withoutAnchors(html.html)).toContain('<ul><li>un</li><li>deux</li></ul>')
    expect(withoutAnchors(html.html)).toContain(
      '<thead><tr><th><p>Recommandation</p></th><th><p>Échéance</p></th></tr></thead>'
    )
    expect(withoutAnchors(html.html)).toContain('<td><p>Clôture</p></td>')
  })

  it('escapes markup coming from the document text', () => {
    const html = renderDocumentPreview(
      docx('<w:p><w:r><w:t>&lt;script&gt;alert(1)&lt;/script&gt;</w:t></w:r></w:p>'),
      '/tmp/x.docx'
    )

    expect(withoutAnchors(html.html)).toContain('&lt;script&gt;alert(1)&lt;/script&gt;')
    expect(html.html).not.toContain('<script>')
  })

  it('inlines embedded images from word/media', () => {
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
    const withMedia = docx(
      `<w:p><w:r><w:drawing><a:blip xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" r:embed="rId5"/></w:drawing></w:r></w:p>`,
      {
        'word/_rels/document.xml.rels': `<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image1.png"/></Relationships>`,
        'word/media/image1.png': png
      }
    )

    const html = renderDocumentPreview(withMedia, '/tmp/logo.docx')

    expect(withoutAnchors(html.html)).toContain('class="doc-image"')
    expect(withoutAnchors(html.html)).toContain('src="data:image/png;base64,')
  })

  it('answers legacy OLE files with a readable reason, not a binary wall', () => {
    expect(() => renderDocumentPreview(new Uint8Array([0xd0, 0xcf, 0x11, 0xe0]), '/tmp/old.doc')).toThrow(
      DocumentPreviewError
    )
    expect(() => renderDocumentPreview(new Uint8Array([0xd0, 0xcf, 0x11, 0xe0]), '/tmp/old.doc')).toThrow(
      /save it as \.docx/
    )
  })
})

describe('renderDocumentPreview — xlsx', () => {
  const styles = `<?xml version="1.0" encoding="UTF-8"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><numFmts count="1"><numFmt numFmtId="164" formatCode="[s].000"/></numFmts><cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/></cellXfs></styleSheet>`

  const workbook = () =>
    zipSync({
      'xl/styles.xml': strToU8(styles),
      'xl/sharedStrings.xml': strToU8(
        `<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>Résultat</t></si><si><t>Charges</t></si></sst>`
      ),
      'xl/workbook.xml': strToU8(
        `<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Compte de résultat" sheetId="1" r:id="rId1"/></sheets></workbook>`
      ),
      'xl/_rels/workbook.xml.rels': strToU8(
        `<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>`
      ),
      'xl/worksheets/sheet1.xml': strToU8(
        `<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>0</v></c><c r="B2"><v>1234.5</v></c></row><row r="3"><c r="A3" s="1"><v>46000.99999710648</v></c><c r="B3" s="2"><v>0.0007210648148148148</v></c></row></sheetData></worksheet>`
      )
    })

  it('renders sheets as tables with numbers and formatted dates', () => {
    const html = renderDocumentPreview(workbook(), '/tmp/resultat.xlsx')

    expect(withoutAnchors(html.html)).toContain('<h2>Compte de résultat</h2>')
    expect(withoutAnchors(html.html)).toContain('<th class="doc-rownum">1</th>')
    expect(withoutAnchors(html.html)).toContain('Charges')
    expect(withoutAnchors(html.html)).toContain('<td class="doc-number">1234.5</td>')
    // A date-only format must not round 23:59:59.750 into tomorrow.
    expect.soft(withoutAnchors(html.html)).toContain('<td class="doc-number">62.300</td>')
    expect(withoutAnchors(html.html)).toContain('<td class="doc-number">2025-12-09</td>')
  })
})

describe('renderDocumentPreview — pptx', () => {
  it('renders slide titles and bullets', () => {
    const zip = zipSync({
      'ppt/slides/slide1.xml': strToU8(
        `<?xml version="1.0" encoding="UTF-8"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:txBody><a:p><a:r><a:t>Revue 2026</a:t></a:r></a:p></p:txBody></p:sp><p:sp><p:txBody><a:p><a:pPr><a:buChar char="•"/></a:pPr><a:r><a:t>Premier point</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>`
      )
    })

    const html = renderDocumentPreview(zip, '/tmp/revue.pptx')

    expect(withoutAnchors(html.html)).toContain('<h2>Revue 2026</h2>')
    expect(withoutAnchors(html.html)).toContain('class="doc-bullet"')
    expect(withoutAnchors(html.html)).toContain('Premier point')
  })
})

describe('renderDocumentPreview — odt', () => {
  it('renders headings, paragraphs and tables from content.xml', () => {
    const zip = zipSync({
      'content.xml': strToU8(
        `<?xml version="1.0" encoding="UTF-8"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"><office:body><office:text><text:h text:outline-level="2">Synthèse</text:h><text:p>Texte <text:span>simple</text:span></text:p><table:table table:name="Chiffres"><table:table-row><table:table-cell><text:p>CA</text:p></table:table-cell></table:table-row></table:table></office:text></office:body></office:document-content>`
      )
    })

    const html = renderDocumentPreview(zip, '/tmp/synthese.odt')

    expect(withoutAnchors(html.html)).toContain('<h2>Synthèse</h2>')
    expect(withoutAnchors(html.html)).toContain('<p>Texte simple</p>')
    expect(withoutAnchors(html.html)).toContain('<caption>Chiffres</caption>')
    expect(withoutAnchors(html.html)).toContain('<td><p>CA</p></td>')
  })
})

describe('renderDocumentPreview — failures', () => {
  it('reports a corrupt container instead of a binary warning', () => {
    expect(() => renderDocumentPreview(new Uint8Array([1, 2, 3, 4]), '/tmp/broken.docx')).toThrow(/not a readable ZIP/)
  })
})

describe('documentPreviewFailureOf', () => {
  it('maps a size-refused read, local or remote, to the too-large card and leaves other errors alone', () => {
    // Local IPC under the user's data-URL cap, and the gateway's 413, as their messages arrive.
    const localRefusal = new Error('File preview failed: file is too large (20971520 bytes; limit 16777216 bytes).')

    expect(documentPreviewFailureOf(localRefusal)).toBe('too-large')
    expect(documentPreviewFailureOf(new Error('413: {"detail":"File too large"}'))).toBe('too-large')
    expect(documentPreviewFailureOf(Object.assign(new Error('x'), { statusCode: 413 }))).toBe('too-large')
    expect(documentPreviewFailureOf(new DocumentPreviewError('bad zip'))).toBe('corrupt')
    expect(documentPreviewFailureOf(new DocumentPreviewError('old', 'legacy'))).toBe('legacy')
    expect(documentPreviewFailureOf(new Error('ENOENT: no such file'))).toBeNull()
  })
})
