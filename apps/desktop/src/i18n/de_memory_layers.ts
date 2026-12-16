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
  details: {
    title: 'Gemerkte Details',
    desc: n => `${n} gespeicherte Details aus Journey durchsuchen: Profilfakten, Umgebungsnotizen und Einträge mit unbestätigtem Datum.`,
    descEmpty: 'Durchsuche, was Hermes über dich und deine Umgebung gespeichert hat – dieselben Einträge wie in Journey.',
    open: 'Suchen',
    dialogTitle: 'Gemerkte Details',
    dialogDesc: 'Profilfakten (USER.md) und Umgebungsnotizen (MEMORY.md) dieses Profils. Die Suche umfasst den vollständigen Text jedes Eintrags, nicht nur die Vorschau.',
    searchPlaceholder: 'Gemerkte Details durchsuchen',
    filters: {
      all: 'Alle',
      profile: 'Profilfakten',
      environment: 'Umgebungsnotizen',
      unverified: 'Unbestätigte Daten',
    },
    loading: 'Gemerkte Details werden geladen…',
    loadFailed: 'Gemerkte Details konnten nicht geladen werden.',
    retry: 'Erneut versuchen',
    empty: 'Für dieses Profil ist noch nichts gespeichert.',
    noMatches: 'Keine passenden Einträge.',
    clearSearch: 'Suche und Filter zurücksetzen',
    matchFurther: 'Treffer weiter unten:',
    sourceLabel: { profile: 'Profilfakt', memory: 'Umgebungsnotiz' },
    dateUnverified: 'Datum unbestätigt',
    dateUnverifiedDesc: 'Dieses Datum ist der letzte Speicherzeitpunkt der Gedächtnisdatei, nicht der Zeitpunkt, an dem Hermes diesen Eintrag gelernt hat.',
    dateUnknown: 'Datum unbekannt',
    savedOn: date => `Datei gespeichert am ${date}`,
    back: 'Zurück zu den Ergebnissen',
    edit: 'Bearbeiten',
    cancel: 'Abbrechen',
    save: 'Speichern',
    saving: 'Wird gespeichert…',
    loadingEntry: 'Eintrag wird geladen…',
    entryFailed: 'Der vollständige Eintrag konnte nicht geladen werden; die gespeicherte Vorschau wird angezeigt.'
  }
}
