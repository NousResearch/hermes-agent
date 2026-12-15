import type { InboxCopy } from './types_inbox'

export const deInbox: InboxCopy = {
  title: 'Posteingang',
  unreadCount: (count: number) => `${count} ungelesen`,
  loading: 'Posteingang wird geladen…',
  loadFailed: 'Posteingang konnte nicht geladen werden',
  emptyTitle: 'Noch keine Ergebnisse',
  emptyDesc:
    'Dieser Posteingang zeigt Ergebnisse, die die geplanten Jobs dieses Profils hierher senden. Die Zustellungseinstellungen und letzten Läufe eines Jobs finden Sie unter Geplante Jobs.',
  running: 'Läuft',
  unread: 'Ungelesen',
  noPreview: 'Ohne Antwort beendet.',
  refresh: 'Aktualisieren',
  refreshing: 'Wird aktualisiert…',
  markReadFailed: 'Ergebnis konnte nicht als gelesen markiert werden',
  newResultsTitle: (count: number) => `${count} neue Ergebnisse geplanter Jobs`,
  newResultsBody: 'Öffne den Posteingang, um sie zu lesen.',
  needsReview: 'Prüfung offen',
  markReviewed: 'Als geprüft markieren',
  reopen: 'Wieder öffnen',
  reviewFailed: 'Prüfung konnte nicht gespeichert werden',
  archived: 'Archiviert',
  older: 'Ältere Ergebnisse anzeigen',
  olderFailed: 'Ältere Ergebnisse konnten nicht geladen werden',
  summary: (unread: number, needsReview: number, kept: number) =>
    `${unread} ungelesen · ${needsReview} zu prüfen · ${kept} gespeichert`,
  alertNotOpenedTitle: 'Ergebnis konnte nicht geöffnet werden',
  alertResultRemoved: 'Dieses Ergebnis wurde entfernt. Stattdessen ist der Posteingang seines Agenten geöffnet.',
  alertOtherOwner: (profile: string) => `Dieses Ergebnis gehört zum Agenten ${profile}. Wechsle zu ihm, um das Ergebnis zu öffnen.`,
  alertUnavailable: 'Das Ergebnis konnte gerade nicht geprüft werden. Stattdessen ist sein Posteingang geöffnet.'
}
