import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const esReportExport: TranslationOverride<Translations['preview']['reportExport']> = {
  button: 'Exportar',
  tip: 'Exportar este informe como Markdown, Word o PDF',
  title: 'Exportar esta versión',
  snapshotNote: 'Exporta el texto que se muestra aquí a una carpeta junto al archivo.',
  checking: 'Comprobando qué puede exportar este equipo…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'Necesita el entorno de documentos. Pide a Hermes que lo configure.',
    python_docx_missing: 'python-docx no está instalado',
    needs_word: 'Necesita la exportación a Word, que no está disponible',
    libreoffice_missing: 'LibreOffice no está instalado',
    remote_workspace:
      'Este archivo está en un espacio de trabajo SSH; la exportación se ejecuta en el equipo donde se ejecuta Hermes',
    not_written: 'La exportación no generó este formato'
  },
  unsupported: 'Este backend no puede exportar informes. Actualiza Hermes para habilitarlo.',
  preflightFailed: 'No se pudo comprobar qué formatos están disponibles',
  exportAction: count => `Exportar ${count} formato${count === 1 ? '' : 's'}`,
  exporting: 'Exportando…',
  doneTitle: 'Informe exportado',
  doneMessage: (files, folder) => `${files} en ${folder}`,
  skipped: items => `No exportado: ${items}`,
  unverified: formats => `Se perdieron enlaces o citas en: ${formats}`,
  openPdf: 'Abrir PDF',
  openCopy: 'Abrir copia',
  showInFolder: 'Mostrar en la carpeta',
  failedTitle: 'La exportación falló'
}
