import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const zhPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) => `${rows.toLocaleString('zh')} 行 · ${columns.toLocaleString('zh')} 列`,
  clipped: (shownRows, totalRows, shownColumns, totalColumns) =>
    shownColumns < totalColumns
      ? `显示 ${totalRows.toLocaleString('zh')} 行中的 ${shownRows.toLocaleString('zh')} 行，${totalColumns} 列中的 ${shownColumns} 列`
      : `显示 ${totalRows.toLocaleString('zh')} 行中的 ${shownRows.toLocaleString('zh')} 行`,
  partialFile: '计数仅涵盖已加载的部分文件。',
  viewOnly: '排序只改变此视图，文件本身不变。',
  empty: '文件为空。',
  unterminatedQuote: '有一个带引号的字段没有闭合。切换到源码查看文件。',
  column: index => `第 ${index} 列`,
  regionLabel: label => `${label} 表格`,
  sortBy: name => `按 ${name} 排序`,
  missing: '缺失',
  emptyText: '空文本'
}
