import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const zhHantPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) => `${rows.toLocaleString('zh-Hant')} 列 · ${columns.toLocaleString('zh-Hant')} 欄`,
  clipped: (shownRows, totalRows, shownColumns, totalColumns) =>
    shownColumns < totalColumns
      ? `顯示 ${totalRows.toLocaleString('zh-Hant')} 列中的 ${shownRows.toLocaleString('zh-Hant')} 列，${totalColumns} 欄中的 ${shownColumns} 欄`
      : `顯示 ${totalRows.toLocaleString('zh-Hant')} 列中的 ${shownRows.toLocaleString('zh-Hant')} 列`,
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
