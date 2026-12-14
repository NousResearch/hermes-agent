import type { RelatedChatsCopy } from './types_related_chats'

export const deRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Zugehörige Chats · ${goalTitle} (${count})`,
  thisChat: 'Dieser Chat',
  untitled: 'Chat ohne Titel',
  unavailable: 'Nicht verfügbar',
  unavailableHint:
    'Dieser Chat wurde entfernt. Der Link bleibt erhalten, aber es wird kein anderer Chat an seiner Stelle geöffnet.',
  open: title => `${title} öffnen`,
  loadFailed: 'Zugehörige Chats konnten nicht geladen werden'
}
