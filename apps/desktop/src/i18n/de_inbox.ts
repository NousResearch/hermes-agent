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
  today: 'Heute',
  earlier: 'Früher',
  saveAsChat: 'Als Chat speichern',
  openSaved: 'Gespeicherten Chat öffnen',
  askFollowUp: 'Nachfrage stellen',
  openFollowUp: 'Nachfrage öffnen',
  keepFailed: 'Ergebnis konnte nicht behalten werden',
  savedNotice: 'Als Chat gespeichert. Er bleibt, wenn dieses Ergebnis aus „Heute“ verschwindet.'
}
