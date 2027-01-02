import type { Translations } from './types'

// The CSV/TSV table view in the file preview (`preview.table`).
export const frPreviewTable: Translations['preview']['table'] = {
  summary: (rows, columns) =>
    `${rows <= 1 ? `${rows} ligne` : `${rows.toLocaleString('fr')} lignes`} · ${columns <= 1 ? `${columns} colonne` : `${columns.toLocaleString('fr')} colonnes`}`,
  range: (first, last, total) =>
    `Lignes ${first.toLocaleString('fr')}–${last.toLocaleString('fr')} sur ${total.toLocaleString('fr')}`,
  columnsClipped: (shown, total) =>
    `${shown.toLocaleString('fr')} colonnes affichées sur ${total.toLocaleString('fr')}`,
  partialFile: 'Les totaux ne couvrent que la partie chargée du fichier.',
  viewOnly: 'Le tri ne change que cet affichage ; le fichier reste inchangé.',
  empty: 'Le fichier est vide.',
  unterminatedQuote: 'Un champ entre guillemets n’est jamais fermé. Passez en Source pour inspecter le fichier.',
  column: index => `Colonne ${index}`,
  regionLabel: label => `Tableau ${label}`,
  sortBy: name => `Trier par ${name}`,
  missing: 'manquant',
  emptyText: 'Texte vide'
}
