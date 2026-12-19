import type { KeptAppsCopy } from './types_kept_apps'

export const deKeptApps: KeptAppsCopy = {
  keep: 'Als App behalten',
  keepTip: 'Diese Seite als App behalten, die du in der Bibliothek wieder öffnen kannst',
  update: 'App aktualisieren',
  updateTip: revision => `Diese Version als Revision ${revision + 1} der behaltenen App speichern`,
  dialogTitle: 'Als App behalten',
  dialogUpdateTitle: 'Behaltene App aktualisieren',
  dialogDescription:
    'Die App öffnet sich über Bibliothek → Apps, auch nach einem Neustart oder wenn dieser Chat weg ist.',
  nameLabel: 'Name',
  upkeepLabel: 'Was sie behält',
  staticLabel: 'Statisch',
  staticHint: 'Öffnet sich jedes Mal wie behalten. Was du eingibst, ist beim Schließen weg.',
  statefulLabel: 'Speichert Einträge',
  statefulHint:
    'Deine Einträge werden auf diesem Computer gespeichert und bleiben bei späteren Updates der Seite erhalten.',
  networkLabel: 'Internetzugriff erlauben',
  networkHint:
    'Erlaubt der Seite, Skripte, Schriften und Daten aus dem Web zu laden. Lass es aus, wenn sie das nicht braucht.',
  offlineLimit:
    'Aus blockiert Webanfragen und externe Dateien der Seite. Es hindert die Seite nicht daran, ihren eigenen Rahmen umzuleiten oder eine WebRTC-Verbindung zu öffnen – behalte nur Seiten, denen du vertraust.',
  costNote: 'Eine behaltene App ruft nie ein Modell auf und läuft nie nach Zeitplan, das Behalten kostet also nichts.',
  sourceNote: 'Ihr HTML bleibt eine bearbeitbare Datei im Ordner dieses Agenten.',
  confirm: 'App behalten',
  confirmUpdate: 'App aktualisieren',
  keeping: 'Wird behalten…',
  kept: 'App behalten',
  keptMessage: (title, path) => `${title} ist in Bibliothek → Apps. Quelle: ${path}`,
  failed: 'Diese App konnte nicht behalten werden',
  tab: 'Apps',
  search: 'Apps durchsuchen',
  emptyTitle: 'Noch keine behaltenen Apps',
  emptyDescription: 'Öffne eine vom Agenten erstellte Seite in der Vorschau und wähle Als App behalten.',
  upkeep: { static: 'Statisch', stateful: 'Speichert Einträge' },
  networkOn: 'Internet an',
  networkOff: 'Offline',
  revision: revision => `Revision ${revision}`,
  updated: 'Aktualisiert',
  sourcePath: 'Quelle',
  copySourcePath: 'Quellpfad kopieren',
  remove: 'Entfernen',
  removeTitle: title => `${title} entfernen?`,
  removeDescription: 'Löscht die App, ihre Revisionen und ihre gespeicherten Einträge aus dem Ordner dieses Agenten.',
  listFailed: 'Behaltene Apps konnten nicht geladen werden',
  loadFailed: 'Diese App konnte nicht geöffnet werden',
  saveFailed: 'Die Einträge dieser App konnten nicht gespeichert werden'
}
