import type { InboxCopy } from './types_inbox'

export const deInbox: InboxCopy = {
  fromChat: 'In deinem Chat',
  messageGone: 'Diese Nachricht ist nicht mehr im Chat. Sie wurde vielleicht gelöscht oder zusammengefasst.',
  openFailed: 'Der Chat konnte nicht geöffnet werden',
  hermesEntry: 'Hermes',
  hermesEntryHint: 'Dein laufender Chat',
  title: 'Posteingang',
  unreadCount: (count: number) => `${count} ungelesen`,
  loading: 'Posteingang wird geladen…',
  loadFailed: 'Posteingang konnte nicht geladen werden',
  emptyTitle: 'Noch keine Ergebnisse',
  emptyDesc:
    'Nachrichten von Hermes und deinen Bots sowie Ergebnisse, die deine geplanten Aufgaben hierher senden. Zustellung und letzte Läufe einer Aufgabe findest du unter Geplante Aufgaben.',
  running: 'Läuft',
  unread: 'Ungelesen',
  noPreview: 'Ohne Antwort beendet.',
  refresh: 'Aktualisieren',
  refreshing: 'Wird aktualisiert…',
  markReadFailed: 'Ergebnis konnte nicht als gelesen markiert werden',
  newResultsTitle: (count: number) => `${count} neue Ergebnisse geplanter Jobs`,
  newResultsBody: 'Öffne den Posteingang, um sie zu lesen.'
}
