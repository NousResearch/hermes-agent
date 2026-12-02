import ExcelJS from 'exceljs'
import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate'
// @vitest-environment node
import { describe, expect, it } from 'vitest'

import { parseXlsx } from './xlsx-preview'
import { preflightXlsx } from './xlsx-preview-security'

async function workbookBytes(build: (book: ExcelJS.Workbook) => void): Promise<ArrayBuffer> {
  const book = new ExcelJS.Workbook()
  build(book)
  const bytes = await book.xlsx.writeBuffer()

  return Uint8Array.from(new Uint8Array(bytes)).buffer
}

describe('XLSX preview', () => {
  it('roundtrips sheet names, text, dimensions and zero-based cells', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Overview')
      sheet.getCell('B2').value = 'hello'
      sheet.getRow(2).height = 30
      sheet.getColumn(2).width = 20
      book.addWorksheet('Empty')
    })

    const result = await parseXlsx(bytes)
    expect(result.sheets.map(sheet => sheet.name)).toEqual(['Overview', 'Empty'])
    expect(result.sheets[0].cells).toContainEqual({ row: 1, column: 1, text: 'hello', style: { textAlign: 'left' } })
    expect(result.sheets[0].rowHeights[1]).toBe(40)
    expect(result.sheets[0].columnWidths[1]).toBe(145)
    expect(result.sheets[1].cells).toEqual([])
  })

  it('formats numbers, dates and cached formulas without evaluating anything', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Values')
      sheet.getCell('A1').value = 1234.5
      sheet.getCell('A1').numFmt = '#,##0.00'
      sheet.getCell('A2').value = { formula: 'A1*2', result: 2469 }
      sheet.getCell('A2').numFmt = '$#,##0.00'
      sheet.getCell('A3').value = { formula: 'WEBSERVICE("https://example.invalid")' }
      sheet.getCell('A4').value = { richText: [{ text: '<img src=x onerror=alert(1)>' }, { text: ' plain' }] }
      sheet.getCell('A5').value = { text: 'click', hyperlink: 'javascript:alert(1)' }
      sheet.getCell('A6').value = new Date('2024-01-02T00:00:00.000Z')
      sheet.getCell('A6').numFmt = 'yyyy-mm-dd'
      sheet.getCell('A7').value = false
      sheet.getCell('A8').value = { error: '#DIV/0!' }
    })

    const result = await parseXlsx(bytes)
    const cells = result.sheets[0].cells
    expect(cells.map(cell => cell.text)).toEqual([
      '1,234.50',
      '$2,469.00',
      '',
      '<img src=x onerror=alert(1)> plain',
      'click',
      '2024-01-02',
      'FALSE',
      '#DIV/0!'
    ])
    expect(cells[1].formula).toBe('A1*2')
    expect(cells[2].formula).toBe('WEBSERVICE("https://example.invalid")')
    // Excel "General" alignment: numbers/dates right, booleans/errors centered,
    // text left — derived from the effective value, including cached formulas.
    expect(cells[0].style.textAlign).toBe('right')
    expect(cells[1].style.textAlign).toBe('right')
    expect(cells[5].style.textAlign).toBe('right')
    expect(cells[6].style.textAlign).toBe('center')
    expect(cells[7].style.textAlign).toBe('center')
    expect(cells[3].style.textAlign).toBe('left')
    expect(cells[4].style.textAlign).toBe('left')
    expect(result.warnings.some(warning => /cached result/i.test(warning))).toBe(true)
    expect(cells[4]).not.toHaveProperty('hyperlink')
  })

  it('maps workbook styling to allowlisted React CSS and preserves merged edge borders', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Styled')
      sheet.mergeCells('A1:B2')
      sheet.getCell('A1').value = 'Title'
      sheet.getCell('A1').font = {
        name: 'Aptos',
        size: 18,
        bold: true,
        italic: true,
        underline: true,
        color: { argb: 'FF123456' }
      }
      sheet.getCell('A1').fill = { type: 'pattern', pattern: 'solid', fgColor: { argb: 'FFABCDEF' } }
      sheet.getCell('A1').alignment = { horizontal: 'center', vertical: 'middle', wrapText: true }
      sheet.getCell('B2').border = {
        right: { style: 'double', color: { argb: 'FF00AA00' } },
        bottom: { style: 'thick', color: { argb: 'FF112233' } }
      }
      sheet.getCell('D3').fill = { type: 'pattern', pattern: 'solid', fgColor: { argb: 'FFFF0000' } }
      sheet.getRow(3).hidden = true
      sheet.getColumn(3).hidden = true
    })

    const sheet = (await parseXlsx(bytes)).sheets[0]
    expect(sheet.merges).toEqual([{ top: 0, left: 0, bottom: 1, right: 1 }])
    const title = sheet.cells.find(cell => cell.row === 0 && cell.column === 0)!
    expect(title.style).toMatchObject({
      fontFamily: 'Aptos',
      fontSize: 24,
      fontWeight: 700,
      fontStyle: 'italic',
      textDecoration: 'underline',
      color: '#123456',
      backgroundColor: '#abcdef',
      textAlign: 'center',
      verticalAlign: 'middle',
      whiteSpace: 'pre-wrap',
      borderRight: '3px double #00aa00',
      borderBottom: '3px solid #112233'
    })
    expect(sheet.cells.some(cell => cell.row === 1 && cell.column === 1)).toBe(false)
    expect(sheet.cells.find(cell => cell.row === 2 && cell.column === 3)?.style.backgroundColor).toBe('#ff0000')
    expect(sheet.rowHeights[2]).toBe(0)
    expect(sheet.columnWidths[2]).toBe(0)
  })

  it('preserves indexed font, fill and border colors beyond the first sixteen entries', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Indexed')

      for (const [row, indexed] of [16, 22, 24, 31, 40, 55, 63, 64, 65, 66, 72].entries()) {
        const cell = sheet.getCell(row + 1, 1)
        cell.value = indexed
        const color: Partial<ExcelJS.Color> & { indexed: number } = { indexed }
        cell.font = { color }
        cell.fill = { type: 'pattern', pattern: 'solid', fgColor: color }
        cell.border = { bottom: { style: 'thin', color } }
      }
    })

    const cells = (await parseXlsx(bytes)).sheets[0].cells
    const colors = ['#800000', '#c0c0c0', '#9999ff', '#ccccff', '#00ccff', '#969696', '#333333', '#000000', '#ffffff', undefined, undefined]
    expect(cells.map(cell => cell.style.color)).toEqual(colors)
    expect(cells.map(cell => cell.style.backgroundColor)).toEqual(colors)
    expect(cells.map(cell => cell.style.borderBottom)).toEqual(colors.map(color => `1px solid ${color ?? '#000000'}`))
  })

  it('resolves theme colors and rejects CSS payloads from workbook style strings', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Safe')
      sheet.getCell('A1').value = 'Theme'
      sheet.getCell('A1').font = {
        color: { theme: 4, tint: 0.5 } as Partial<ExcelJS.Color> & { tint: number },
        name: 'url(https://evil.invalid/font)',
        size: 9999
      }
      sheet.getCell('A2').value = 'Unsafe color'
      sheet.getCell('A2').font = { color: { argb: 'url(https://evil.invalid)' } }
    })

    const cells = (await parseXlsx(bytes)).sheets[0].cells
    expect(cells[0].style.color).toBe('#a7c0de')
    expect(cells[0].style.fontSize).toBe(192)
    expect(cells[0].style).not.toHaveProperty('fontFamily')
    expect(cells[1].style).not.toHaveProperty('color')
    expect(JSON.stringify(cells.map(cell => cell.style))).not.toContain('url(')
  })

  it('removes defined names and opaque active packages before ExcelJS sees them', async () => {
    const bytes = await workbookBytes(book => {
      book.addWorksheet('Sheet').getCell('A1').value = 1
    })

    const files = unzipSync(new Uint8Array(bytes))
    files['xl/workbook.xml'] = strToU8(
      strFromU8(files['xl/workbook.xml']).replace(
        '</workbook>',
        '<definedNames><definedName name="huge">Sheet!$A$1:$XFD$1048576</definedName></definedNames></workbook>'
      )
    )
    files['xl/vbaProject.bin'] = new Uint8Array([1, 2, 3])
    files['xl/embeddings/oleObject1.bin'] = new Uint8Array([4, 5, 6])
    files['xl/worksheets/sheet1.xml'] = strToU8(
      strFromU8(files['xl/worksheets/sheet1.xml']).replace(
        '</worksheet>',
        '<dataValidations><dataValidation sqref="A1:XFD1048576" type="whole"><formula1>1</formula1></dataValidation></dataValidations></worksheet>'
      )
    )
    const sanitized = unzipSync(preflightXlsx(Uint8Array.from(zipSync(files)).buffer))
    expect(strFromU8(sanitized['xl/worksheets/sheet1.xml'])).not.toContain('dataValidations')
    expect(strFromU8(sanitized['xl/workbook.xml'])).not.toContain('definedNames')
    expect(sanitized).not.toHaveProperty('xl/vbaProject.bin')
    expect(sanitized).not.toHaveProperty('xl/embeddings/oleObject1.bin')
  })

  it('bounds number formatter size', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Format')
      sheet.getCell('A1').value = 1
      sheet.getCell('A1').numFmt = '0.' + '0'.repeat(1024)
    })

    await expect(parseXlsx(bytes)).rejects.toThrow(/XLSX preview limit/)
  })

  it('bounds displayed shared-string expansion across cells', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Repeated')
      const text = 'x'.repeat(32767)

      for (let row = 1; row <= 300; row++) {
        sheet.getCell(row, 1).value = text
      }
    })

    const outcome = await parseXlsx(bytes).then(
      () => 'accepted',
      (error: Error) => error.message
    )

    expect(outcome).toMatch(/XLSX preview limit/)
  })

  it('does not expose hidden worksheets as visible tabs', async () => {
    const bytes = await workbookBytes(book => {
      book.addWorksheet('Visible').getCell('A1').value = 'public'
      book.addWorksheet('Hidden', { state: 'hidden' }).getCell('A1').value = 'hidden'
      book.addWorksheet('Very hidden', { state: 'veryHidden' }).getCell('A1').value = 'secret'
    })

    const result = await parseXlsx(bytes)
    expect(result.sheets.map(sheet => sheet.name)).toEqual(['Visible'])
    expect(result.warnings.some(warning => /hidden worksheet/i.test(warning))).toBe(true)
  })

  it('preserves Excel date serials around the fictitious leap day and the 1904 epoch', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Dates')

      for (const [index, serial] of [1, 59, 60, 61].entries()) {
        sheet.getCell(index + 1, 1).value = serial
        sheet.getCell(index + 1, 1).numFmt = 'yyyy-mm-dd'
      }
    })

    expect((await parseXlsx(bytes)).sheets[0].cells.map(cell => cell.text)).toEqual([
      '1900-01-01',
      '1900-02-28',
      '1900-02-29',
      '1900-03-01'
    ])

    const epoch1904 = await workbookBytes(book => {
      book.properties.date1904 = true
      const cell = book.addWorksheet('1904').getCell('A1')
      cell.value = 1
      cell.numFmt = 'yyyy-mm-dd'
    })

    expect((await parseXlsx(epoch1904)).sheets[0].cells[0].text).toBe('1904-01-02')
  })

  it('bounds aggregate sparse row extents across worksheets before loading', async () => {
    const bytes = await workbookBytes(book => {
      book.addWorksheet('One').getCell('A100000').value = 1
      book.addWorksheet('Two').getCell('A100000').value = 2
    })

    expect(() => preflightXlsx(bytes)).toThrow(/XLSX preview limit/)
  })

  it('lets explicit horizontal alignment override the General default', async () => {
    const bytes = await workbookBytes(book => {
      const sheet = book.addWorksheet('Aligned')
      sheet.getCell('A1').value = 42
      sheet.getCell('A1').alignment = { horizontal: 'center' }
    })

    const cells = (await parseXlsx(bytes)).sheets[0].cells
    expect(cells[0].style.textAlign).toBe('center')
  })

  it.each([
    ['row reference', '<row r="100001"><c r="A100001"><v>1</v></c></row>'],
    ['column reference', '<row r="1"><c r="XFD1"><v>1</v></c></row>'],
    ['encoded row reference', '<row r="&#49;00001"><c r="A1"><v>1</v></c></row>'],
    ['merge expansion', '</sheetData><mergeCells><mergeCell ref="A1:AMJ100000"/></mergeCells><sheetData>'],
    ['column expansion', '</sheetData><cols><col min="1" max="16384" width="10"/></cols><sheetData>'],
    ['sparse dimension', '</sheetData><dimension ref="A1:XFD1048576"/><sheetData>'],
    ['DTD', '<!DOCTYPE x [<!ENTITY x "boom">]>']
  ])('rejects %s before the workbook loader', async (_label, payload) => {
    const bytes = await workbookBytes(book => {
      book.addWorksheet('Sheet').getCell('A1').value = 1
    })

    const files = unzipSync(new Uint8Array(bytes))
    const xml = strFromU8(files['xl/worksheets/sheet1.xml'])
    files['xl/worksheets/sheet1.xml'] = strToU8(
      xml.replace(/<sheetData>.*?<\/sheetData>/s, `<sheetData>${payload}</sheetData>`)
    )
    await expect(parseXlsx(Uint8Array.from(zipSync(files)).buffer)).rejects.toThrow(/XLSX preview limit|Invalid XLSX/)
  })

  it('rejects malformed, oversized and excessive-entry ZIPs', async () => {
    await expect(parseXlsx(new ArrayBuffer(4))).rejects.toThrow(/Invalid XLSX/)
    await expect(parseXlsx(new ArrayBuffer(32 * 1024 * 1024 + 1))).rejects.toThrow(/XLSX preview limit/)
    const files = Object.fromEntries(Array.from({ length: 4097 }, (_, index) => [`f${index}`, new Uint8Array()]))
    await expect(parseXlsx(Uint8Array.from(zipSync(files)).buffer)).rejects.toThrow(/XLSX preview limit/)
  })
})
