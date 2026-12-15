import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const jaPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) => `${rows.toLocaleString('ja')} 行 · ${columns.toLocaleString('ja')} 列`,
  range: (first, last, total) =>
    `${total.toLocaleString('ja')} 行中 ${first.toLocaleString('ja')}–${last.toLocaleString('ja')} 行目`,
  columnsClipped: (shown, total) => `${total.toLocaleString('ja')} 列中 ${shown.toLocaleString('ja')} 列を表示`,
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
