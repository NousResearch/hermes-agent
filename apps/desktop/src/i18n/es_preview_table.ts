import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const esPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) =>
    `${rows === 1 ? '1 fila' : `${rows.toLocaleString('es')} filas`} · ${columns === 1 ? '1 columna' : `${columns.toLocaleString('es')} columnas`}`,
  clipped: (shownRows, totalRows, shownColumns, totalColumns) =>
    shownColumns < totalColumns
      ? `Mostrando ${shownRows.toLocaleString('es')} de ${totalRows.toLocaleString('es')} filas, ${shownColumns} de ${totalColumns} columnas`
      : `Mostrando ${shownRows.toLocaleString('es')} de ${totalRows.toLocaleString('es')} filas`,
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
