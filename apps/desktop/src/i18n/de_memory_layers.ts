import type { MemoryLayersTranslations } from './types_memory_layers'

export const deMemoryLayers: MemoryLayersTranslations = {
  activeProvider: 'Aktiver Speicheranbieter',
  selectedProvider: 'Ausgewählter Speicheranbieter',
  selectedDesc: current => `Noch nicht aktiv: Sitzungen nutzen weiter ${current}, bis diese Auswahl gespeichert ist.`,
  builtinMemory: 'nur integrierten Speicher',
  noProvider: 'Keiner — nur integrierter Speicher',
  noProviderDesc:
    'Hermes nutzt nur die integrierte Ebene unten. Wähle unter Einstellungen › Speicher & Kontext einen externen Anbieter, um einen hinzuzufügen.',
  providerDesc: name => `${name} ergänzt jede Sitzung um eigene Erinnerungen, zusätzlich zur integrierten Ebene.`,
  providerNotReadyDesc: name =>
    `${name} ist der gespeicherte Anbieter, liefert aber erst Erinnerungen, wenn er bereit ist. Die integrierte Ebene funktioniert so oder so.`,
  providerUnknownDesc: name => `${name} ist der gespeicherte Anbieter; Hermes konnte nicht lesen, ob er bereit ist.`,
  statusUnavailable: 'Speicherstatus nicht verfügbar',
  statusUnavailableDesc: 'Konnte nicht lesen, welcher Speicheranbieter aktiv ist und ob er bereit ist.',
  retry: 'Erneut versuchen',
  status: {
    ready: 'bereit',
    needs_config: 'Einrichtung nötig',
    unavailable: 'nicht verfügbar',
    missing: 'nicht installiert'
  },
  builtinLayer: 'Integrierte Ebene',
  onByDefault: 'Standardmäßig an',
  on: 'An',
  off: 'Aus',
  onlyFile: file => `nur ${file}`,
  builtinDesc:
    'MEMORY.md und USER.md sind Hermes’ eigener Speicher, unabhängig von externen Anbietern. Beide werden standardmäßig in Sitzungen geladen; die Schalter für Speicher und Benutzerprofil unter Einstellungen › Speicher & Kontext schalten sie einzeln ab. Ein Anbieter ergänzt diese Ebene, er ersetzt sie nie.',
  reviewChat: {
    title: 'Diesen Chat prüfen',
    action: 'Diesen Chat prüfen',
    running: 'Wird geprüft…',
    untitled: 'Unbenannter Chat',
    noChatDesc:
      'Öffne zuerst einen Chat. Eine Prüfung liest einen Chat; sie baut kein Gedächtnis aus anderen Chats neu auf.',
    scopeDesc: title => `Liest nur „${title}“ mit dem konfigurierten Prüfmodell. Andere Chats werden nicht gelesen.`,
    lastReview: 'Letzte Prüfung',
    readMessages: count => `${count} Nachrichten dieses Chats gelesen`,
    pendingDesc: 'Läuft im Hintergrund. Bis zum Ende wird nichts gespeichert.',
    notStartedDesc: 'Die Prüfung wurde nicht gestartet.',
    failedDesc: error => `Fehlgeschlagen: ${error}. Nichts wurde geändert.`,
    unknownError: 'das Prüfmodell hat einen Fehler gemeldet',
    stoppedDesc: 'Angehalten, weil ein neuer Zug begann. Nichts weiter wurde geändert.',
    unchangedDesc: 'Fertig: In diesem Chat war nichts speicherwürdig. Das Gedächtnis ist unverändert.',
    savedDesc: count =>
      `${count === 1 ? '1 Änderung' : `${count} Änderungen`} gespeichert. Neue Chats laden sie; offene Chats behalten ihr Anfangsgedächtnis.`,
    stagedDesc: count =>
      `${count === 1 ? '1 Änderung wartet' : `${count} Änderungen warten`} auf deine Freigabe (/memory pending oder /skills pending). Erst nach Freigabe aktiv.`,
    state: {
      pending: 'Läuft',
      not_started: 'Nicht gestartet',
      failed: 'Fehlgeschlagen',
      stopped: 'Angehalten',
      unchanged: 'Keine Änderungen',
      saved: 'Gespeichert',
      staged: 'Freigabe nötig'
    }
  }
}
