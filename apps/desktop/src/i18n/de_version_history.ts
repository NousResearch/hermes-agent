import type { VersionHistoryTranslations } from './types_version_history'

export const deVersionHistory: VersionHistoryTranslations = {
  title: 'Versionsverlauf',
  previewFile: 'Dateivorschau',
  loading: 'Versionen werden geladen',
  loadFailed: reason => `Die Versionen konnten nicht geladen werden: ${reason}`,
  retry: 'Erneut versuchen',
  emptyTitle: 'Noch keine gespeicherten Versionen',
  emptyBody: 'Hermes speichert eine Version, bevor es eine Datei ändert. Diese Datei ist noch in keiner enthalten.',
  disabledTitle: 'Checkpoints sind ausgeschaltet',
  disabledBody:
    'Schalte Checkpoints unter Einstellungen → Sicherheit ein, dann speichert Hermes eine Version, bevor es eine Datei ändert.',
  openSettings: 'Checkpoint-Einstellungen öffnen',
  unsupportedTitle: 'Der Versionsverlauf ist hier nicht verfügbar',
  unsupportedBody:
    'Diese Unterhaltung läuft auf einem älteren Hermes. Aktualisiere es, um Dateiversionen anzusehen und wiederherzustellen.',
  noSessionTitle: 'Öffne zuerst die Unterhaltung',
  noSessionBody: 'Öffne eine Unterhaltung im selben Projektordner, um die gespeicherten Versionen zu sehen.',
  sandboxTitle: 'Keine Versionen für diesen Ordner',
  sandboxBody:
    'Diese Unterhaltung arbeitet in einem Container oder über SSH. Hermes behält Versionen nur für Ordner auf dem Computer, auf dem es läuft.',
  current: 'Aktuell',
  beforeEdit: 'Vor einer Dateiänderung',
  beforeCommand: command => `Vor dem Ausführen von: ${command}`,
  beforeRestore: 'Vor einer Wiederherstellung',
  changes: 'Änderungen',
  changesHint: 'Was die Wiederherstellung ändert: Grüne Zeilen kommen zurück, rote fallen weg.',
  same: 'Entspricht der aktuellen Datei.',
  unavailable: 'Für diese Version gibt es keine Vorschau.',
  restore: 'Diese Version wiederherstellen',
  restoring: 'Wird wiederhergestellt…',
  confirmTitle: name => `${name} wiederherstellen?`,
  confirmBody: when =>
    `Die Datei wird auf die Version vom ${when} zurückgesetzt. Ihr aktueller Inhalt wird ersetzt. Andere Dateien und diese Unterhaltung bleiben unverändert.`,
  restored: when => `Version vom ${when} wiederhergestellt.`,
  conflict:
    'Es wurde nichts wiederhergestellt, weil sich die Datei nach dem Öffnen dieses Vergleichs geändert hat. Der Vergleich ist jetzt aktuell: Prüfe ihn und stelle dann erneut wieder her.',
  restoreFailed: reason => `Die Datei wurde nicht wiederhergestellt. ${reason}`,
  unsaved:
    'Diese Datei hat in der Vorschau ungespeicherte Änderungen. Speichere oder verwirf sie, bevor du eine Version wiederherstellst.',
  saveCopy: 'Kopie speichern',
  copySaved: when => `Kopie der Version vom ${when} gespeichert.`,
  copyFailed: reason => `Die Kopie wurde nicht gespeichert. ${reason}`
}
