import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const arReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: 'تصدير',
  tip: 'تصدير هذا التقرير بصيغة Markdown أو Word أو PDF',
  title: 'تصدير هذا الإصدار',
  snapshotNote: 'يصدّر النص المعروض هنا إلى مجلد بجوار الملف.',
  checking: 'جار التحقق مما يمكن لهذا الحاسوب تصديره…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'يحتاج إلى بيئة المستندات. اطلب من Hermes إعدادها.',
    python_docx_missing: 'python-docx غير مثبّت',
    needs_word: 'يحتاج إلى تصدير Word، وهو غير متاح',
    libreoffice_missing: 'LibreOffice غير مثبّت',
    remote_workspace: 'هذا الملف موجود في مساحة عمل SSH؛ يعمل التصدير على الحاسوب الذي يشغّل Hermes',
    not_written: 'لم يكتب التصدير هذا التنسيق'
  },
  unsupported: 'لا تستطيع هذه الخلفية تصدير التقارير. حدّث Hermes لتفعيل ذلك.',
  preflightFailed: 'تعذّر التحقق من الصيغ المتاحة',
  exportAction: count => `تصدير الصيغ (${count})`,
  exporting: 'جار التصدير…',
  doneTitle: 'تم تصدير التقرير',
  doneMessage: (files, folder) => `${files} في ${folder}`,
  skipped: items => `لم يُصدَّر: ${items}`,
  unverified: formats => `فُقدت روابط أو اقتباسات في: ${formats}`,
  openPdf: 'فتح PDF',
  openCopy: 'فتح النسخة',
  showInFolder: 'إظهار في المجلد',
  failedTitle: 'فشل التصدير'
}
