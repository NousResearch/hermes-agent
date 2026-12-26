import type { Translations } from './types'

// The Markdown preview's Export menu (`preview.reportExport`).
export const ptReportExport: Translations['preview']['reportExport'] = {
  button: 'Exportar',
  tip: 'Exporte este relatório como Markdown, Word ou PDF',
  title: 'Exportar esta versão',
  snapshotNote: 'Exporta o texto mostrado aqui para uma pasta ao lado do arquivo.',
  checking: 'Verificando o que este computador pode exportar…',
  formats: { md: 'Markdown (.md)', docx: 'Word (.docx)', pdf: 'PDF (.pdf)' },
  reasons: {
    documents_env_missing: 'Precisa do ambiente de documentos. Peça ao Hermes para configurá-lo.',
    python_docx_missing: 'python-docx não está instalado',
    needs_word: 'Precisa da exportação para Word, que está indisponível',
    libreoffice_missing: 'LibreOffice não está instalado',
    remote_workspace: 'Este arquivo está em um workspace SSH; a exportação roda no computador que executa o Hermes',
    not_written: 'A exportação não gerou este formato'
  },
  unsupported: 'Este backend não pode exportar relatórios. Atualize o Hermes para habilitar.',
  preflightFailed: 'Não foi possível verificar quais formatos estão disponíveis',
  exportAction: count => `Exportar ${count} formato${count === 1 ? '' : 's'}`,
  exporting: 'Exportando…',
  doneTitle: 'Relatório exportado',
  doneMessage: (files, folder) => `${files} em ${folder}`,
  skipped: items => `Não exportado: ${items}`,
  unverified: formats => `Links ou citações não sobreviveram em: ${formats}`,
  openPdf: 'Abrir PDF',
  openCopy: 'Abrir cópia',
  showInFolder: 'Mostrar na pasta',
  failedTitle: 'Falha na exportação'
}
