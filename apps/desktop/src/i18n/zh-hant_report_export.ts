import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const zhHantReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: '匯出',
  tip: '將此報告匯出為 Markdown、Word 或 PDF',
  title: '匯出此版本',
  snapshotNote: '將此處顯示的文字匯出到檔案旁邊的資料夾中。',
  checking: '正在檢查這台電腦可以匯出的格式…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: '需要文件環境。請讓 Hermes 進行設定。',
    python_docx_missing: '未安裝 python-docx',
    needs_word: '需要 Word 匯出，但目前無法使用',
    libreoffice_missing: '未安裝 LibreOffice',
    remote_workspace: '此檔案位於 SSH 工作區；匯出會在執行 Hermes 的電腦上進行',
    not_written: '匯出未寫入此格式'
  },
  unsupported: '此後端無法匯出報告。請更新 Hermes 以啟用此功能。',
  preflightFailed: '無法檢查可用的格式',
  exportAction: count => `匯出 ${count} 種格式`,
  exporting: '正在匯出…',
  doneTitle: '報告已匯出',
  doneMessage: (files, folder) => `${files}，位於 ${folder}`,
  skipped: items => `未匯出：${items}`,
  unverified: formats => `以下格式中遺失了連結或引用：${formats}`,
  openPdf: '開啟 PDF',
  openCopy: '開啟副本',
  showInFolder: '在資料夾中顯示',
  failedTitle: '匯出失敗'
}
