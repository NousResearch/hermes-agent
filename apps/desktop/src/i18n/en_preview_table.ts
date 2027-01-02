import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const enPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) =>
    `${rows === 1 ? '1 row' : `${rows.toLocaleString()} rows`} · ${columns === 1 ? '1 column' : `${columns.toLocaleString()} columns`}`,
  range: (first, last, total) => `Rows ${first.toLocaleString()}–${last.toLocaleString()} of ${total.toLocaleString()}`,
  columnsClipped: (shown, total) => `Showing ${shown.toLocaleString()} of ${total.toLocaleString()} columns`,
  partialFile: 'Counts cover the loaded part of the file only.',
  viewOnly: 'Sorting reorders this view only; the file is unchanged.',
  empty: 'File is empty.',
  unterminatedQuote: 'A quoted field never closes. Switch to Source to inspect the file.',
  column: index => `Column ${index}`,
  regionLabel: label => `${label} table`,
  sortBy: name => `Sort by ${name}`,
  missing: 'missing',
  emptyText: 'Empty text'
}
