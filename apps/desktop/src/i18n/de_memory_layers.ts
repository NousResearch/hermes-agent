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
  pendingMemory: {
    title: 'Ausstehende Speicheränderungen',
    description: 'Prüfe die Änderungen, die Hermes im Speicher speichern möchte, bevor sie wirksam werden.',
    loading: 'Ausstehende Speicheränderungen werden geladen…',
    emptyTitle: 'Keine ausstehenden Speicheränderungen',
    emptyDescription:
      'Hermes hat nichts zur Prüfung. Neue Speicher-Schreibvorgänge erscheinen hier, wenn die Genehmigung aktiv ist.',
    originBackground: 'Hintergrund-Review',
    originForeground: 'Vorgeschlagene Änderung',
    originUnknown: 'Änderung am Speicher',
    targetMemory: 'Agentenspeicher (MEMORY.md)',
    targetUser: 'Dein Profil (USER.md)',
    actionAdd: 'Hinzufügen',
    actionEdit: 'Ändern',
    actionRemove: 'Entfernen',
    before: 'Vorher',
    after: 'Nachher',
    stale: 'Veraltet',
    unpinned: 'Nicht prüfbar',
    staleWhy:
      'Der Eintrag hat sich geändert, nachdem dies vorgeschlagen wurde, daher kann die Änderung nicht so übernommen werden. Verwirf sie und bitte Hermes erneut.',
    unpinnedWhy:
      'Hermes findet den Eintrag nicht, auf dem diese Änderung beruht. Verwirf sie und bitte Hermes erneut.',
    approve: 'Übernehmen',
    discard: 'Verwerfen',
    approveAll: 'Alle übernehmen',
    discardAll: 'Alle verwerfen',
    done: 'Fertig',
    retry: 'Erneut versuchen',
    approvalGateOn: 'Genehmigung: An',
    approvalGateOff: 'Genehmigung: Aus',
    loadFailed: 'Ausstehende Speicheränderungen konnten nicht geladen werden.',
    approveFailed: 'Diese Änderung konnte nicht übernommen werden.',
    discardFailed: 'Diese Änderung konnte nicht verworfen werden.',
    partialFailure: count =>
      count === 1
        ? '1 Änderung konnte nicht übernommen werden und bleibt in der Liste.'
        : `${count} Änderungen konnten nicht übernommen werden und bleiben in der Liste.`,
    pendingRowDesc: count => (count === 1 ? '1 Änderung wartet auf Prüfung.' : `${count} Änderungen warten auf Prüfung.`),
    pendingRowAction: 'Prüfen',
    reviewChanges: 'Änderungen prüfen'
  }
}
