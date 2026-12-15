import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const arPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) => `${rows.toLocaleString('ar')} صف · ${columns.toLocaleString('ar')} عمود`,
  clipped: (shownRows, totalRows, shownColumns, totalColumns) =>
    shownColumns < totalColumns
      ? `عرض ${shownRows.toLocaleString('ar')} من ${totalRows.toLocaleString('ar')} صف، و${shownColumns} من ${totalColumns} عمود`
      : `عرض ${shownRows.toLocaleString('ar')} من ${totalRows.toLocaleString('ar')} صف`,
  partialFile: 'تشمل الأعداد الجزء المحمَّل من الملف فقط.',
  viewOnly: 'الفرز يغيّر هذا العرض فقط؛ الملف لا يتغيّر.',
  empty: 'الملف فارغ.',
  unterminatedQuote: 'حقل بين علامتي اقتباس لا يُغلق أبدًا. انتقل إلى المصدر لفحص الملف.',
  column: index => `العمود ${index}`,
  regionLabel: label => `جدول ${label}`,
  sortBy: name => `الفرز حسب ${name}`,
  missing: 'مفقود',
  emptyText: 'نص فارغ'
}
