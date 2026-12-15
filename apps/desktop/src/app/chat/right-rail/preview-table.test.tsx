import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { DelimitedTablePreview, TABLE_MAX_ROWS } from './preview-table'

function renderTable(text: string, truncated = false) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <DelimitedTablePreview delimiter="," label="data.csv" text={text} truncated={truncated} />
    </I18nProvider>
  )
}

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

  it('reports shown versus total rows on a large table', () => {
    const body = Array.from({ length: 1200 }, (_, index) => `${index},x`).join('\n')
    const { container } = renderTable(`n,label\n${body}\n`)

    expect(container.querySelectorAll('tbody tr')).toHaveLength(TABLE_MAX_ROWS)
    expect(container.querySelector('[data-table-summary]')?.textContent).toBe('1,200 rows · 2 columns')
    expect(container.querySelector('[data-table-clipped]')?.textContent).toBe('Showing 500 of 1,200 rows')
  })

  it('says the counts are partial when only the head of the file was read', () => {
    const { container } = renderTable('a\n1\n"cut\ninside a field', true)

    expect(columnText(container, 0)).toEqual(['1'])

    expect(container.querySelector('[data-table-partial]')?.textContent).toBe(
      'Counts cover the loaded part of the file only.'
    )
  })
})
