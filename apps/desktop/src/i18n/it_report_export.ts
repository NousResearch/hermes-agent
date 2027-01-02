import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const itReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: 'Esporta',
  tip: 'Esporta questo report in Markdown, Word o PDF',
  title: 'Esporta questa versione',
  snapshotNote: 'Esporta il testo mostrato qui in una cartella accanto al file.',
  checking: 'Controllo dei formati che questo computer può esportare…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'Serve l’ambiente per i documenti. Chiedi a Hermes di configurarlo.',
    python_docx_missing: 'python-docx non è installato',
    needs_word: 'Serve l’esportazione in Word, che non è disponibile',
    libreoffice_missing: 'LibreOffice non è installato',
    remote_workspace: 'Questo file si trova in uno spazio di lavoro SSH; l’esportazione avviene sul computer che esegue Hermes',
    not_written: 'L’esportazione non ha prodotto questo formato'
  },
  unsupported: 'Questo backend non può esportare report. Aggiorna Hermes per attivare la funzione.',
  preflightFailed: 'Impossibile verificare quali formati sono disponibili',
  exportAction: count => `Esporta ${count} format${count === 1 ? 'o' : 'i'}`,
  exporting: 'Esportazione…',
  doneTitle: 'Report esportato',
  doneMessage: (files, folder) => `${files} in ${folder}`,
  skipped: items => `Non esportati: ${items}`,
  unverified: formats => `Link o citazioni non sono stati conservati in: ${formats}`,
  openPdf: 'Apri PDF',
  openCopy: 'Apri copia',
  showInFolder: 'Mostra nella cartella',
  failedTitle: 'Esportazione non riuscita'
}
