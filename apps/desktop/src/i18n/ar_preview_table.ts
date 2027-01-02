import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const arPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) => `${rows.toLocaleString('ar')} صف · ${columns.toLocaleString('ar')} عمود`,
  range: (first, last, total) =>
    `الصفوف ${first.toLocaleString('ar')}–${last.toLocaleString('ar')} من ${total.toLocaleString('ar')}`,
  columnsClipped: (shown, total) => `عرض ${shown.toLocaleString('ar')} من ${total.toLocaleString('ar')} عمود`,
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
