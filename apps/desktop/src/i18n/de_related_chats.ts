import type { RelatedChatsCopy } from './types_related_chats'

export const deRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Zugehörige Chats · ${goalTitle} (${count})`,
  thisChat: 'Dieser Chat',
  untitled: 'Chat ohne Titel',
  unavailable: 'Nicht verfügbar',
  unavailableHint:
    'Dieser Chat wurde entfernt. Der Link bleibt erhalten, aber es wird kein anderer Chat an seiner Stelle geöffnet.',
  open: title => `${title} öffnen`,
  loadFailed: 'Zugehörige Chats konnten nicht geladen werden',
  briefings: {
    label: (goalTitle, count) => `Briefings · ${goalTitle} (${count})`,
    resume: report => `${report} fortsetzen`,
    openNext: 'Nächstes Briefing öffnen',
    open: report => `${report} öffnen`,
    read: 'Gelesen',
    unread: 'Noch nicht gelesen',
    unavailable: 'Nicht verfügbar',
    openFailed: 'Briefing konnte nicht geöffnet werden',
    confirmFailed: 'Angezeigt, aber nicht als gelesen gespeichert.',
    notMarked: reason => `${reason} Nichts wurde als gelesen markiert.`,
    fellThrough: goalTitle => `Das gewünschte Briefing fehlt, daher wurde das nächste für ${goalTitle} geöffnet.`,
    viewerHint: goalTitle => `Briefing für ${goalTitle}`
  }
}
