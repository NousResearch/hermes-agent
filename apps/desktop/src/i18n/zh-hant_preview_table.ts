import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const zhHantPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) => `${rows.toLocaleString('zh-Hant')} 列 · ${columns.toLocaleString('zh-Hant')} 欄`,
  range: (first, last, total) =>
    `第 ${first.toLocaleString('zh-Hant')}–${last.toLocaleString('zh-Hant')} 列，共 ${total.toLocaleString('zh-Hant')} 列`,
  columnsClipped: (shown, total) =>
    `顯示 ${total.toLocaleString('zh-Hant')} 欄中的 ${shown.toLocaleString('zh-Hant')} 欄`,
  partialFile: '計數僅涵蓋已載入的部分檔案。',
  viewOnly: '排序只改變此檢視，檔案本身不變。',
  empty: '檔案是空的。',
  unterminatedQuote: '有一個加引號的欄位沒有關閉。切換到原始碼檢查檔案。',
  column: index => `第 ${index} 欄`,
  regionLabel: label => `${label} 表格`,
  sortBy: name => `依 ${name} 排序`,
  missing: '缺漏',
  emptyText: '空白文字'
}
