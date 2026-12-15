import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const dePreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) =>
    `${rows === 1 ? '1 Zeile' : `${rows.toLocaleString('de')} Zeilen`} · ${columns === 1 ? '1 Spalte' : `${columns.toLocaleString('de')} Spalten`}`,
  clipped: (shownRows, totalRows, shownColumns, totalColumns) =>
    shownColumns < totalColumns
      ? `${shownRows.toLocaleString('de')} von ${totalRows.toLocaleString('de')} Zeilen, ${shownColumns} von ${totalColumns} Spalten angezeigt`
      : `${shownRows.toLocaleString('de')} von ${totalRows.toLocaleString('de')} Zeilen angezeigt`,
  partialFile: 'Die Zählung umfasst nur den geladenen Teil der Datei.',
  viewOnly: 'Sortieren ändert nur diese Ansicht, nicht die Datei.',
  empty: 'Die Datei ist leer.',
  unterminatedQuote:
    'Ein Feld in Anführungszeichen wird nie geschlossen. Wechsle zu Quelltext, um die Datei zu prüfen.',
  column: index => `Spalte ${index}`,
  regionLabel: label => `Tabelle ${label}`,
  sortBy: name => `Nach ${name} sortieren`,
  missing: 'fehlt',
  emptyText: 'Leerer Text'
}
