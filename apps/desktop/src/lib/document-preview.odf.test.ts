// @vitest-environment jsdom
import { strToU8, zipSync } from 'fflate'
import { describe, expect, it } from 'vitest'

import { renderDocumentPreview } from '@/lib/document-preview'

const NS = [
  'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"',
  'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"',
  'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"',
  'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"'
].join(' ')

const odf = (body: string) =>
  zipSync({
    'content.xml': strToU8(
      `<?xml version="1.0" encoding="UTF-8"?><office:document-content ${NS}><office:body>${body}</office:body></office:document-content>`
    )
  })

const cell = (text: string, extra = '') => `<table:table-cell${extra}><text:p>${text}</text:p></table:table-cell>`
const row = (cells: string, extra = '') => `<table:table-row${extra}>${cells}</table:table-row>`
const sheet = (rows: string) =>
  odf(`<office:spreadsheet><table:table table:name="S">${rows}</table:table></office:spreadsheet>`)

/** `[rowNumber, cellCount]` per rendered spreadsheet row. */
function sheetRows(html: string): Array<[string, string[]]> {
  const host = document.createElement('div')
  host.innerHTML = html

  return Array.from(host.querySelectorAll('tr')).map(tr => [
    tr.querySelector('th')?.textContent ?? '',
    Array.from(tr.querySelectorAll('td')).map(td => td.textContent ?? '')
  ])
}

const widths = (html: string) => {
  const host = document.createElement('div')
  host.innerHTML = html

  return Array.from(host.querySelectorAll('tr')).map(tr =>
    Array.from(tr.querySelectorAll('td')).reduce((sum, td) => sum + Number(td.getAttribute('colspan') ?? '1'), 0)
  )
}

describe('ODF tables — repeated, grouped and header rows', () => {
  it('expands repeats, includes header rows and nested groups, numbers rows logically and aligns columns', () => {
    const result = renderDocumentPreview(
      sheet(
        `<table:table-header-rows>${row(cell('Nom') + cell('Total') + cell('Note'))}</table:table-header-rows>` +
          row(cell('a') + cell('1'), ' table:number-rows-repeated="2"') +
          row('<table:table-cell table:number-columns-repeated="3"/>', ' table:number-rows-repeated="2"') +
          `<table:table-row-group><table:table-rows>${row(cell('b'))}</table:table-rows>` +
          `<table:table-row-group>${row('<table:table-cell/>' + cell('c'))}</table:table-row-group></table:table-row-group>` +
          row('<table:table-cell table:number-columns-repeated="1024"/>', ' table:number-rows-repeated="1048000"')
      ),
      '/tmp/groups.ods'
    )

    expect(result.truncated).toBe(false)
    expect(sheetRows(result.html)).toEqual([
      ['1', ['Nom', 'Total', 'Note']],
      ['2', ['a', '1', '']],
      ['3', ['a', '1', '']],
      ['4', ['']],
      ['5', ['']],
      ['6', ['b', '']],
      ['7', ['', 'c', '']]
    ])
    expect(widths(result.html)).toEqual([3, 3, 3, 3, 3, 3, 3])
  })

  it('keeps ODT tables whose rows sit in header and group containers', () => {
    const result = renderDocumentPreview(
      odf(
        `<office:text><table:table table:name="T"><table:table-header-rows>${row(cell('H'))}</table:table-header-rows>` +
          `<table:table-row-group>${row(cell('x'), ' table:number-rows-repeated="2"')}</table:table-row-group></table:table></office:text>`
      ),
      '/tmp/t.odt'
    )

    expect(result.truncated).toBe(false)
    expect(result.html).toContain(
      '<tbody><tr><td><p>H</p></td></tr><tr><td><p>x</p></td></tr><tr><td><p>x</p></td></tr></tbody>'
    )
  })
})

describe('ODF display limits', () => {
  it('caps total columns per row, not each repeat, and reports the cut', () => {
    const wide = Array.from({ length: 100 }, (_, index) =>
      cell(`v${index}`, ' table:number-columns-repeated="64"')
    ).join('')
    const started = performance.now()
    const result = renderDocumentPreview(sheet(row(wide, ' table:number-rows-repeated="500"')), '/tmp/wide.ods')

    expect(performance.now() - started).toBeLessThan(5000)
    expect(result.truncated).toBe(true)
    const rows = sheetRows(result.html)
    expect(rows).toHaveLength(500)
    expect(rows.every(([, cells]) => cells.length === 64)).toBe(true)
  })

  it('caps rows, sheets and slides and reports each cut', () => {
    const tallSheet = renderDocumentPreview(
      sheet(row(cell('x'), ' table:number-rows-repeated="100000000"')),
      '/tmp/tall.ods'
    )
    expect(sheetRows(tallSheet.html)).toHaveLength(500)
    expect(tallSheet.truncated).toBe(true)

    const manySheets = renderDocumentPreview(
      odf(
        `<office:spreadsheet>${Array.from({ length: 12 }, (_, index) => `<table:table table:name="S${index}">${row(cell('x'))}</table:table>`).join('')}</office:spreadsheet>`
      ),
      '/tmp/many.ods'
    )
    expect(manySheets.html.match(/class="doc-sheet"/g)).toHaveLength(8)
    expect(manySheets.truncated).toBe(true)

    const deck = renderDocumentPreview(
      odf(
        `<office:presentation>${Array.from({ length: 90 }, (_, index) => `<draw:page draw:name="P${index}"><text:p>s${index}</text:p></draw:page>`).join('')}</office:presentation>`
      ),
      '/tmp/deck.odp'
    )
    expect(deck.html.match(/class="doc-slide"/g)).toHaveLength(80)
    expect(deck.truncated).toBe(true)
  })

  it('charges spanning blanks even when a wider row follows the short rows', () => {
    const narrow = row(cell('x'.repeat(8190)), ' table:number-rows-repeated="1020"')
    const wide = row(cell('a') + cell('b') + cell('c'))
    const result = renderDocumentPreview(
      odf(`<office:text><table:table>${narrow}${wide}</table:table></office:text>`),
      '/w/width.odt'
    )
    expect(result.truncated).toBe(true)
    expect(result.html).toContain('xxx')
  })

  it('bounds ODT table repeats and space runs', () => {
    const result = renderDocumentPreview(
      odf(
        `<office:text><text:p>a<text:s text:c="1000"/>b</text:p><table:table>${row(cell('z', ' table:number-columns-repeated="1000000"'), ' table:number-rows-repeated="1000000000"')}</table:table></office:text>`
      ),
      '/tmp/bomb.odt'
    )

    expect(result.truncated).toBe(true)
    expect(result.html.length).toBeLessThan(64 * 1024 * 1024)
    expect(result.html).toContain(`<p>a${' '.repeat(256)}b</p>`)
  })
})
