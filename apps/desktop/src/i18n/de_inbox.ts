import type { InboxCopy } from './types_inbox'

export const deInbox: InboxCopy = {
  title: 'Posteingang',
  unreadCount: (count: number) => `${count} ungelesen`,
  loading: 'Posteingang wird geladen…',
  loadFailed: 'Posteingang konnte nicht geladen werden',
  unsupported:
    'Das verbundene Hermes bietet keinen Posteingang. Falls es eine ältere Version ist, aktualisieren Sie es und versuchen Sie es erneut.',
  emptyTitle: 'Noch keine Ergebnisse',
  emptyDesc:
    'Dieser Posteingang zeigt Ergebnisse, die die geplanten Jobs hierher senden. Die Zustellungseinstellungen und letzten Läufe eines Jobs finden Sie unter Geplante Jobs.',
  running: 'Läuft',
  all: 'Alle',
  unread: 'Ungelesen',
  caughtUp: 'Alles gelesen',
  showAll: 'Alle Ergebnisse anzeigen',
  earlierResults: (count: number) => `${count} ${count === 1 ? 'früheres Ergebnis' : 'frühere Ergebnisse'}`,
  failedCount: (count: number) => `${count} fehlgeschlagen`,
  runningCount: (count: number) => `${count} laufend`,
  noPreview: 'Ohne Antwort beendet.',
  rowActions: (name: string) => `Aktionen für ${name}`,
  refresh: 'Aktualisieren',
  refreshing: 'Wird aktualisiert…',
  markReadFailed: 'Ergebnis konnte nicht als gelesen markiert werden',
  markAllReadFailed: 'Es konnten nicht alle Ergebnisse als gelesen markiert werden',
  newResultsTitle: (count: number) => `${count} neue Ergebnisse geplanter Jobs`,
  newResultsBody: 'Öffne den Posteingang, um sie zu lesen.',
  resultGone: 'Dieses Ergebnis ist nicht mehr im Posteingang.'
}
