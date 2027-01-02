import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const zhReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: '导出',
  tip: '将此报告导出为 Markdown、Word 或 PDF',
  title: '导出此版本',
  snapshotNote: '将此处显示的文本导出到文件旁边的文件夹中。',
  checking: '正在检查这台电脑可以导出的格式…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: '需要文档环境。请让 Hermes 进行设置。',
    python_docx_missing: '未安装 python-docx',
    needs_word: '需要 Word 导出，但它不可用',
    libreoffice_missing: '未安装 LibreOffice',
    remote_workspace: '此文件位于 SSH 工作区；导出在运行 Hermes 的电脑上进行',
    not_written: '导出未写入此格式'
  },
  unsupported: '此后端无法导出报告。请更新 Hermes 以启用此功能。',
  preflightFailed: '无法检查可用的格式',
  exportAction: count => `导出 ${count} 种格式`,
  exporting: '正在导出…',
  doneTitle: '报告已导出',
  doneMessage: (files, folder) => `${files}，位于 ${folder}`,
  skipped: items => `未导出：${items}`,
  unverified: formats => `以下格式中丢失了链接或引用：${formats}`,
  openPdf: '打开 PDF',
  openCopy: '打开副本',
  showInFolder: '在文件夹中显示',
  failedTitle: '导出失败'
}
