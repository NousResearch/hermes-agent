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
  sidebarLayout: 'Seitenleisten-Layout',
  results: 'Posteingangs-Ergebnisse',
  selectPrompt: 'Wähle ein Ergebnis, um es zu lesen.',
  openChat: 'Chat öffnen',
  viewRun: 'Lauf ansehen',
  runningNote: 'Läuft noch. Du kannst zusehen und antworten, sobald er fertig ist.',
  searchResults: 'Ergebnisse durchsuchen',
  searchPlaceholder: 'Ergebnisse durchsuchen',
  unreadOnly: 'Nur ungelesene',
  noMatches: 'Keine Ergebnisse passen zu deiner Suche.',
  clearSearch: 'Suche löschen',
  noUnread: 'Keine ungelesenen Ergebnisse.',
  backToChats: 'Zurück zu den Chats',
  openTable: 'Posteingang als Tabelle öffnen'
}
