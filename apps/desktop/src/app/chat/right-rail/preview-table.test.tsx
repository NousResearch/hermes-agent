import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { performScopedFind, releaseFindScope } from '@/lib/find-in-page-scope'

import { DelimitedTablePreview, TABLE_OVERSCAN_ROWS } from './preview-table'

function renderTable(text: string, truncated = false) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <DelimitedTablePreview delimiter="," label="data.csv" text={text} truncated={truncated} />
    </I18nProvider>
  )
}

// jsdom has no layout: give the scroller a 600 px viewport and each drawn row 25 px.
beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
    return this.hasAttribute('data-table-scroller') ? 600 : this.hasAttribute('data-index') ? 25 : 0
  })
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(800)
})

afterEach(() => vi.restoreAllMocks())

const columnText = (container: HTMLElement, index: number) =>
  [...container.querySelectorAll('tbody tr')].map(row => row.querySelectorAll('td')[index]?.textContent)

describe('DelimitedTablePreview', () => {
  it('sorts a numeric column by value and keeps identifiers, empty text and missing cells distinct', () => {
    const { container } = renderTable('id,amount,note\n007,10,""\n010,2,\n')

    expect(columnText(container, 0)).toEqual(['007', '010'])
    expect(container.querySelector('[data-cell="empty"]')?.textContent).toBe('""')
    expect(container.querySelector('[data-cell="missing"]')?.textContent).toBe('missing')

    fireEvent.click(screen.getByRole('button', { name: 'Sort by amount' }))
    expect(columnText(container, 1)).toEqual(['2', '10'])
    expect(columnText(container, 0)).toEqual(['010', '007'])
    // The row header keeps the file's record number through the sort.
    expect([...container.querySelectorAll('tbody th')].map(cell => cell.textContent)).toEqual(['2', '1'])

    fireEvent.click(screen.getByRole('button', { name: 'Sort by amount' }))
    expect(columnText(container, 1)).toEqual(['10', '2'])
  })

  describe('on a long table', () => {
    const scrollTo = (scroller: HTMLElement, top: number) => {
      Object.defineProperty(scroller, 'scrollTop', { configurable: true, value: top })
      fireEvent.scroll(scroller)
    }

    const rowIds = (container: HTMLElement) =>
      [...container.querySelectorAll('tbody tr[data-row-id]')].map(row => Number(row.getAttribute('data-row-id')))

    it('reaches every loaded row by scrolling, in file order, with a bounded DOM', () => {
      const body = Array.from({ length: 1200 }, (_, index) => `${index + 1},x`).join('\n')
      const { container } = renderTable(`n,label\n${body}\n`)
      const scroller = container.querySelector<HTMLElement>('[data-table-scroller]')!
      const bound = Math.ceil(600 / 25) + 2 * TABLE_OVERSCAN_ROWS + 2

      expect(container.querySelector('[data-table-summary]')?.textContent).toBe('1,200 rows · 2 columns')
      expect(container.querySelector('[data-table-range]')?.textContent).toMatch(/^Rows 1–2\d of 1,200$/)
      expect(container.querySelectorAll('tbody tr[data-row-id]').length).toBeLessThanOrEqual(bound)

      // Row 501 of the unsorted file, then the very last record.
      scrollTo(scroller, 30 + 500 * 25)
      expect(rowIds(container)).toContain(501)
      expect(container.querySelector('[data-table-range]')?.textContent).toMatch(/^Rows 50\d–52\d of 1,200$/)
      expect(container.querySelectorAll('tbody tr[data-row-id]').length).toBeLessThanOrEqual(bound)

      scrollTo(scroller, 30 + 1200 * 25 - 600)
      expect(rowIds(container).at(-1)).toBe(1200)
      expect(container.querySelector('[data-table-range]')?.textContent).toMatch(/^Rows 1,1\d\d–1,200 of 1,200$/)
      expect(container.querySelectorAll('tbody tr[data-row-id]').length).toBeLessThanOrEqual(bound)
    })
  })

  it('finds and reveals a value in a row that is not mounted', () => {
    const body = Array.from({ length: 1200 }, (_, index) => `${index + 1},${index === 899 ? 'needle' : 'x'}`).join('\n')
    const { container } = renderTable(`n,label\n${body}\n`)

    vi.spyOn(container.querySelector('[data-table-scroller]')!, 'scrollHeight', 'get').mockReturnValue(30 + 1200 * 25)

    expect(container.textContent).not.toContain('needle')
    expect(performScopedFind(container, 'needle', { findNext: false, forward: true })).toEqual({ activeOrdinal: 1, count: 1 })
    expect(container.querySelector('mark[data-find-active]')?.closest('tr')?.getAttribute('data-row-id')).toBe('900')

    releaseFindScope()
  })

  it('says the counts are partial when only the head of the file was read', () => {
    const { container } = renderTable('a\n1\n"cut\ninside a field', true)

    expect(columnText(container, 0)).toEqual(['1'])

    expect(container.querySelector('[data-table-partial]')?.textContent).toBe(
      'Counts cover the loaded part of the file only.'
    )
  })
})
