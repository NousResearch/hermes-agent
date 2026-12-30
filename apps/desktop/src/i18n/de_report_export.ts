import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const deReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: 'Exportieren',
  tip: 'Diesen Bericht als Markdown, Word oder PDF exportieren',
  title: 'Diese Version exportieren',
  snapshotNote: 'Exportiert den hier angezeigten Text in einen Ordner neben der Datei.',
  checking: 'Prüfe, was dieser Computer exportieren kann…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'Benötigt die Dokumentumgebung. Bitte Hermes, sie einzurichten.',
    python_docx_missing: 'python-docx ist nicht installiert',
    needs_word: 'Benötigt den Word-Export, der nicht verfügbar ist',
    libreoffice_missing: 'LibreOffice ist nicht installiert',
    remote_workspace:
      'Diese Datei liegt in einem SSH-Arbeitsbereich; der Export läuft auf dem Computer, auf dem Hermes läuft',
    not_written: 'Der Export hat dieses Format nicht geschrieben'
  },
  unsupported: 'Dieses Backend kann keine Berichte exportieren. Aktualisiere Hermes, um es zu aktivieren.',
  preflightFailed: 'Verfügbare Formate konnten nicht geprüft werden',
  exportAction: count => `${count} ${count === 1 ? 'Format' : 'Formate'} exportieren`,
  exporting: 'Exportiere…',
  doneTitle: 'Bericht exportiert',
  doneMessage: (files, folder) => `${files} in ${folder}`,
  skipped: items => `Nicht exportiert: ${items}`,
  unverified: formats => `Links oder Zitate gingen verloren in: ${formats}`,
  openPdf: 'PDF öffnen',
  openCopy: 'Kopie öffnen',
  showInFolder: 'Im Ordner anzeigen',
  failedTitle: 'Export fehlgeschlagen'
}
