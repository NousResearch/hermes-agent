import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const ruReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: 'Экспорт',
  tip: 'Экспортировать этот отчёт в Markdown, Word или PDF',
  title: 'Экспортировать эту версию',
  snapshotNote: 'Экспортирует показанный здесь текст в папку рядом с файлом.',
  checking: 'Проверяем, что может экспортировать этот компьютер…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'Нужна среда для документов. Попросите Hermes её настроить.',
    python_docx_missing: 'python-docx не установлен',
    needs_word: 'Нужен экспорт в Word, а он недоступен',
    libreoffice_missing: 'LibreOffice не установлен',
    remote_workspace:
      'Этот файл находится в рабочей области SSH; экспорт выполняется на компьютере, где работает Hermes',
    not_written: 'Этот формат не был записан при экспорте'
  },
  unsupported: 'Этот бэкенд не умеет экспортировать отчёты. Обновите Hermes, чтобы включить экспорт.',
  preflightFailed: 'Не удалось проверить доступные форматы',
  exportAction: count => `Экспортировать форматов: ${count}`,
  exporting: 'Экспорт…',
  doneTitle: 'Отчёт экспортирован',
  doneMessage: (files, folder) => `${files} в ${folder}`,
  skipped: items => `Не экспортировано: ${items}`,
  unverified: formats => `Ссылки или цитаты потеряны в: ${formats}`,
  openPdf: 'Открыть PDF',
  openCopy: 'Открыть копию',
  showInFolder: 'Показать в папке',
  failedTitle: 'Экспорт не удался'
}
