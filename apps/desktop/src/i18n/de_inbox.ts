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
  resultGone: 'Dieses Ergebnis ist nicht mehr im Posteingang.',
  waiting: {
    title: 'Wartet auf dich',
    count: (count: number) => `${count} warten auf dich`,
    kinds: {
      approval: 'Freigabe',
      card: 'Blockierte Karte',
      lost_turn: 'Unterbrochener Durchlauf',
      question: 'Frage'
    },
    blocks: {
      chat: () => 'Dieser Chat wartet auf deine Antwort',
      nothing: () => 'Der Chat arbeitet an etwas anderem weiter',
      queue: (held: number) => `Dieser Chat steht still. Wartende Nachrichten: ${held}`,
      task: (held: number) => `Die Karte steht still. Wartende Karten: ${held}`,
      turn: () => 'Der laufende Durchlauf wartet auf deine Antwort'
    },
    choices: {
      once: 'Einmal erlauben',
      session: 'Für diesen Chat erlauben',
      deny: 'Ablehnen',
      discard: 'Loslassen'
    },
    untitled: 'Chat ohne Titel',
    answerLabel: 'Deine Antwort',
    openChat: 'Chat öffnen',
    dismiss: 'Frage verwerfen',
    alreadyAnswered: (answer: string) => `Bereits beantwortet: ${answer}`,
    inChat: 'Du hast seitdem in diesem Chat geschrieben, die Frage ist geschlossen. Antworte dort, falls sie noch wichtig ist.',
    seeChat: 'Diese Anfrage hat Details, die hier nicht hineinpassen. Öffne den Chat, um sie zu erlauben.',
    gone: 'Das wartet nicht mehr auf dich: beantwortet, abgelaufen oder der Chat ist weg.',
    answerFailed: 'Antwort konnte nicht gesendet werden'
  }
}
