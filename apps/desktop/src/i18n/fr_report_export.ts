import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const frReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: 'Exporter',
  tip: 'Exporter ce rapport en Markdown, Word ou PDF',
  title: 'Exporter cette version',
  snapshotNote: 'Exporte le texte affiché ici dans un dossier à côté du fichier.',
  checking: 'Vérification de ce que cet ordinateur peut exporter…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'Nécessite l’environnement documents. Demandez à Hermes de le configurer.',
    python_docx_missing: 'python-docx n’est pas installé',
    needs_word: 'Nécessite l’export Word, qui n’est pas disponible',
    libreoffice_missing: 'LibreOffice n’est pas installé',
    remote_workspace:
      'Ce fichier se trouve dans un espace de travail SSH ; l’export s’exécute sur l’ordinateur où tourne Hermes',
    not_written: 'L’export n’a pas écrit ce format'
  },
  unsupported: 'Ce backend ne peut pas exporter de rapports. Mettez Hermes à jour pour l’activer.',
  preflightFailed: 'Impossible de vérifier les formats disponibles',
  exportAction: count => `Exporter ${count} format${count === 1 ? '' : 's'}`,
  exporting: 'Export en cours…',
  doneTitle: 'Rapport exporté',
  doneMessage: (files, folder) => `${files} dans ${folder}`,
  skipped: items => `Non exporté : ${items}`,
  unverified: formats => `Des liens ou citations ont été perdus dans : ${formats}`,
  openPdf: 'Ouvrir le PDF',
  openCopy: 'Ouvrir la copie',
  showInFolder: 'Afficher dans le dossier',
  failedTitle: 'Échec de l’export'
}
