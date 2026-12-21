// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { sanitizeDocumentHtml } from '@/app/chat/right-rail/preview-document'

import { renderDocumentPreview } from './document-preview'

// Real openpyxl output, one of them re-saved by LibreOffice so formulas carry
// cached results (see __fixtures__/document-preview/generate_xlsx_dates.py).
const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), '__fixtures__/document-preview')

function cells(name: string): Record<string, { className: string; text: string }> {
  const rendered = renderDocumentPreview(new Uint8Array(readFileSync(join(FIXTURES, name))), `/work/${name}`)
  const host = document.createElement('div')

  host.innerHTML = sanitizeDocumentHtml(rendered.html)

  return Object.fromEntries(
    Array.from(host.querySelectorAll('[data-cell]')).map(node => [
      node.getAttribute('data-cell') ?? '',
      { className: node.getAttribute('class') ?? '', text: node.textContent ?? '' }
    ])
  )
}

describe('XLSX preview shows dates, times and formulas as the workbook stores them', () => {
  it('reads the 1904 date system and keeps clock times and durations apart from dates', () => {
    const sheet = cells('timesheet-1904.xlsx')

    expect(sheet.A2.text).toBe('2026-12-09')
    expect(sheet.B2.text).toBe('9:05:07 AM')
    expect(sheet.C2.text).toBe('60:00:00')
    expect(sheet.D2.text).toBe('01:02.3')
    expect(sheet.E2.text).toBe('2026-12-09 17:30')
    // Saved without results: the formula shows, marked, never an empty cell.
    expect(sheet.F2).toEqual({ className: 'doc-formula', text: '=SUM(C2:D2)' })
    expect(sheet.G2).toEqual({ className: 'doc-formula', text: '="Week "&TEXT(A2,"ww")' })
  })

  it('keeps cached string results as text and honours the 1900 leap-year quirk', () => {
    const sheet = cells('recalculated.xlsx')

    expect(sheet.B2).toEqual({ className: '', text: '2024' })
    expect(sheet.C2.text).toBe('60:00')
    expect(sheet.D2.text).toBe('1900-02-28')
    expect(sheet.E2).toEqual({ className: '', text: '' })
  })
})
