import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const jaPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) => `${rows.toLocaleString('ja')} 行 · ${columns.toLocaleString('ja')} 列`,
  clipped: (shownRows, totalRows, shownColumns, totalColumns) =>
    shownColumns < totalColumns
      ? `${totalRows.toLocaleString('ja')} 行中 ${shownRows.toLocaleString('ja')} 行、${totalColumns} 列中 ${shownColumns} 列を表示`
      : `${totalRows.toLocaleString('ja')} 行中 ${shownRows.toLocaleString('ja')} 行を表示`,
  partialFile: '件数は読み込まれた部分だけを数えています。',
  viewOnly: '並べ替えはこの表示だけに適用され、ファイルは変更されません。',
  empty: 'ファイルは空です。',
  unterminatedQuote: '引用符で囲まれたフィールドが閉じていません。ソースに切り替えてファイルを確認してください。',
  column: index => `列 ${index}`,
  regionLabel: label => `${label} の表`,
  sortBy: name => `${name} で並べ替え`,
  missing: '欠損',
  emptyText: '空のテキスト'
}
