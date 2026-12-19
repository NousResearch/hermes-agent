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
  saveFailed: 'Die Einträge dieser App konnten nicht gespeichert werden',
  issues: {
    bind: 'Issue-Button hinzufügen',
    bindTitle: 'Button zum Anlegen von Issues hinzufügen',
    bindDescription: (host, agent) =>
      `Jeder Klick legt nach deiner Prüfung ein Issue in diesem Repository auf ${host} an, als Agent ${agent}. Die Seite kann ihn weder drücken noch das Ziel ändern.`,
    bindConfirm: 'Genehmigen',
    labelField: 'Button-Beschriftung',
    repoField: 'Repository',
    composeDescription: (repo, app) =>
      `Schreibe das Issue für ${repo}. Nichts wird gesendet, bevor du prüfst und bestätigst. (${app})`,
    titleField: 'Titel',
    bodyField: 'Text',
    titleRequired: 'Gib dem Issue einen Titel',
    review: 'Prüfen',
    previewTitle: 'Dieses Issue anlegen?',
    previewEffect: (repo, host, agent) =>
      `Legt genau ein Issue in ${repo} auf ${host} an, als Agent ${agent}, mit diesem Titel und Text. Sonst ändert sich nichts.`,
    emptyBody: '(leer)',
    fileConfirm: 'Issue anlegen',
    filed: (repo, number) => `${repo} #${number} angelegt`,
    unknown: repo =>
      `An ${repo} gesendet, aber keine Antwort erhalten – prüfe das Repository, bevor du es erneut anlegst`,
    receipts: 'Issue-Buttons',
    receiptsTitle: 'Issue-Buttons und angelegte Issues',
    receiptsDescription:
      'Aus den Aufzeichnungen dieses Computers, nicht der Seite. Beim Widerrufen bleiben angelegte Issues aufgeführt.',
    close: 'Schließen',
    noButtons: 'Noch keine Issue-Buttons.',
    buttonLine: (label, repo, host, status) => `${label} → ${repo} auf ${host} (${status})`,
    revoke: 'Widerrufen',
    revokeTitle: label => `${label} widerrufen?`,
    revokeDescription: (label, repo) =>
      `${label} legt keine Issues mehr in ${repo} an. Angelegte Issues bleiben aufgeführt.`,
    noReceipts: 'Noch keine Issues angelegt.',
    receiptLine: (title, repo, result, when) => `${title} — ${repo} ${result}, ${when}`,
    statusUnknown: '(Ergebnis unbekannt)'
  },
  actions: {
    approve: 'Schaltfläche hinzufügen',
    approveTitle: 'Schaltfläche für diese App hinzufügen',
    approveDescription:
      'Die Schaltfläche liegt neben der Seite, nicht in ihr: Die Seite kann sie nicht drücken, und jeder Druck fragt zuerst nach.',
    labelField: 'Beschriftung',
    targetField: 'Fügt einen Eintrag hinzu zu',
    approveConfirm: 'Genehmigen',
    runEffect: (target, app, agent) =>
      `Fügt ${target} in ${app} einen Eintrag hinzu, als Agent ${agent}. Sonst ändert sich nichts.`,
    valueField: 'Eintrag',
    valueRequired: 'Gib den Eintrag ein',
    runConfirm: 'Vorschlagen',
    proposed: target => `Vorgeschlagen für ${target}`,
    snapshot: 'Momentaufnahme',
    snapshotTitle: 'Offline-Kopie der gespeicherten Einträge',
    snapshotDescription:
      'Speichert eine Datei mit allen Einträgen, die diese App gespeichert hat, einschließlich deiner letzten Änderung. Skripte werden nicht ausgeführt, daher können Ansichten fehlen, die die App erst beim Ausführen aufbaut, und die Datei kann keine Aktionen der App in deinem Namen ausführen.',
    snapshotPanel: (source, agent, when, entries) =>
      `${source} · von Agent ${agent} · ${when} · ${entries} gespeicherte Einträge`,
    snapshotSave: 'Datei speichern',
    snapshotUnsaved: 'Keine Momentaufnahme erstellt: Deine letzte Änderung konnte nicht gespeichert werden',
    snapshotFailed: 'Die Momentaufnahme konnte nicht erstellt werden',
    proposals: 'Vorgeschlagene Einträge',
    proposalsTitle: 'Vorschläge und Schaltflächen',
    proposalsDescription:
      'Was die freigegebenen Schaltflächen dieser App vorgeschlagen haben, gespeichert auf diesem Computer. Die Seite kann diese Liste weder lesen noch ändern.',
    proposalsFailed: 'Vorschläge konnten nicht gelesen werden',
    buttonsHeading: 'Freigegebene Schaltflächen',
    noButtons: 'Keine freigegebenen Schaltflächen.',
    buttonLine: (label, target, when) => `${label} · fügt zu ${target} hinzu · freigegeben ${when}`,
    revoke: 'Widerrufen',
    revokeTitle: label => `„${label}“ widerrufen?`,
    revokeDescription: (label, target) =>
      `„${label}“ verschwindet, spätere Klicks werden abgelehnt. Bereits auf ${target} vorgeschlagene Einträge bleiben.`,
    itemsHeading: 'Vorgeschlagen',
    noProposals: 'Noch nichts vorgeschlagen.',
    proposalLine: (value, target, agent, when) => `${value} · auf ${target} · als Agent ${agent} · ${when}`
  }
}
