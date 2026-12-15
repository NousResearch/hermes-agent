import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const esPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) =>
    `${rows === 1 ? '1 fila' : `${rows.toLocaleString('es')} filas`} · ${columns === 1 ? '1 columna' : `${columns.toLocaleString('es')} columnas`}`,
  range: (first, last, total) =>
    `Filas ${first.toLocaleString('es')}–${last.toLocaleString('es')} de ${total.toLocaleString('es')}`,
  columnsClipped: (shown, total) => `Mostrando ${shown.toLocaleString('es')} de ${total.toLocaleString('es')} columnas`,
  partialFile: 'Los recuentos solo cubren la parte cargada del archivo.',
  viewOnly: 'Ordenar solo cambia esta vista; el archivo no se modifica.',
  empty: 'El archivo está vacío.',
  unterminatedQuote: 'Un campo entre comillas nunca se cierra. Cambia a Código fuente para revisar el archivo.',
  column: index => `Columna ${index}`,
  regionLabel: label => `Tabla ${label}`,
  sortBy: name => `Ordenar por ${name}`,
  missing: 'falta',
  emptyText: 'Texto vacío'
}
