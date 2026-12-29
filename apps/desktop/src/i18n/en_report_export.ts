import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const enReportExport: Translations['preview']['reportExport'] = {
  button: 'Export',
  tip: 'Export this report as Markdown, Word or PDF',
  title: 'Export this version',
  snapshotNote: 'Exports the text shown here into a folder next to the file.',
  checking: 'Checking what this computer can export…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'Needs the documents environment. Ask Hermes to set it up.',
    python_docx_missing: 'python-docx is not installed',
    needs_word: 'Needs Word export, which is unavailable',
    libreoffice_missing: 'LibreOffice is not installed',
    remote_workspace: 'This file is on an SSH workspace; export runs on the computer running Hermes',
    not_written: 'The export did not write this format'
  },
  unsupported: 'This backend cannot export reports. Update Hermes to enable it.',
  preflightFailed: 'Could not check which formats are available',
  exportAction: count => `Export ${count} format${count === 1 ? '' : 's'}`,
  exporting: 'Exporting…',
  doneTitle: 'Report exported',
  doneMessage: (files, folder) => `${files} in ${folder}`,
  skipped: items => `Not exported: ${items}`,
  unverified: formats => `Links or quotes did not survive in: ${formats}`,
  openPdf: 'Open PDF',
  openCopy: 'Open copy',
  showInFolder: 'Show in folder',
  failedTitle: 'Export failed'
}
