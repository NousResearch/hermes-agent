// @vitest-environment jsdom
import { strToU8, zipSync } from 'fflate'
import { describe, expect, it } from 'vitest'

import { DocumentPreviewError, renderDocumentPreview } from '@/lib/document-preview'

// Small benign packages that each push one archive-ingestion bound: what the
// file declares must not decide how much the window allocates or what it says.

const ODF_HEAD =
  'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"'

const odt = (paragraphs: string, extra: Record<string, Uint8Array> = {}) =>
  zipSync({
    'content.xml': strToU8(
      `<?xml version="1.0" encoding="UTF-8"?><office:document-content ${ODF_HEAD}><office:body><office:text>${paragraphs}</office:text></office:body></office:document-content>`
    ),
    ...extra
  })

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

describe('document preview archive bounds', () => {
  it('caps ODF space expansion across the document and keeps ordinary spacing', () => {
    const ordinary = renderDocumentPreview(
      odt('<text:p>a<text:s text:c="3"/>b<text:s text:c="-2"/>c</text:p>'),
      '/w/a.odt'
    )

    expect(ordinary.html).toContain('<p>a   b c</p>')

    // One huge count, and many individually modest counts that add up.
    const huge = odt('<text:p>x<text:s text:c="400000000"/>y</text:p>')
    const spread = odt('<text:p>x<text:s text:c="600000"/></text:p><text:p>y<text:s text:c="600000"/></text:p>')

    expect(failureOf(() => renderDocumentPreview(huge, '/w/huge.odt')).failure).toBe('too-large')
    expect(failureOf(() => renderDocumentPreview(spread, '/w/spread.odt')).failure).toBe('too-large')
  })

  it('encodes a DOCX image once per drawn copy within budget, however many ids alias it', () => {
    // 1 MiB of image bytes behind 5,000 relationship ids, 20 of them drawn: the
    // 8 MiB budget admits 8 copies and the rest are dropped, not encoded.
    const image = new Uint8Array(1024 * 1024).fill(7)
    const ids = Array.from({ length: 5000 }, (_, index) => `rId${index + 1}`)
    const rels = ids
      .map(
        id =>
          `<Relationship Id="${id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/one.png"/>`
      )
      .join('')
    const drawn = ids
      .slice(0, 20)
      .map(
        id =>
          `<w:p><w:r><w:drawing><a:blip xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" r:embed="${id}"/></w:drawing></w:r></w:p>`
      )
      .join('')
    const zip = zipSync({
      'word/document.xml': strToU8(
        `<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>${drawn}</w:body></w:document>`
      ),
      'word/_rels/document.xml.rels': strToU8(
        `<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${rels}</Relationships>`
      ),
      'word/media/one.png': image
    })

    const started = performance.now()
    const rendered = renderDocumentPreview(zip, '/w/aliases.docx')

    expect(rendered.truncated).toBe(true)
    expect(rendered.html.match(/class="doc-image"/g)).toHaveLength(8)
    expect(rendered.html.length).toBeLessThan(12 * 1024 * 1024)
    expect(performance.now() - started).toBeLessThan(5000)
  })

  it('names a password-protected ODF as encrypted instead of corrupt', () => {
    // LibreOffice's layout: parts STORED as ciphertext, the manifest carrying
    // `manifest:encryption-data` for each one.
    const manifest = `<?xml version="1.0" encoding="UTF-8"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.3"><manifest:file-entry manifest:full-path="/" manifest:media-type="application/vnd.oasis.opendocument.text"/><manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml" manifest:size="3937"><manifest:encryption-data manifest:checksum-type="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0#sha256-1k" manifest:checksum="AA=="><manifest:algorithm manifest:algorithm-name="http://www.w3.org/2001/04/xmlenc#aes256-cbc" manifest:initialisation-vector="AA=="/></manifest:encryption-data></manifest:file-entry></manifest:manifest>`
    const ciphertext = new Uint8Array(256).map((_, index) => (index * 151 + 17) % 256)
    const zip = zipSync({
      'META-INF/manifest.xml': strToU8(manifest),
      'content.xml': [ciphertext, { level: 0 }]
    })

    const failure = failureOf(() => renderDocumentPreview(zip, '/w/locked.odt'))

    expect(failure.failure).toBe('encrypted')
    expect(failure.reason).toMatch(/password-protected/)
    // An ordinary manifest still renders.
    const plain = odt('<text:p>open</text:p>', {
      'META-INF/manifest.xml': strToU8(
        manifest.replace(/<manifest:encryption-data[\s\S]*?<\/manifest:encryption-data>/, '')
      )
    })

    expect(renderDocumentPreview(plain, '/w/open.odt').html).toContain('<p>open</p>')
  })
})
