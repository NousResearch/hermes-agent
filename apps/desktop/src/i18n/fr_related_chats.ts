import type { RelatedChatsCopy } from './types_related_chats'

export const frRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Discussions liées · ${goalTitle} (${count})`,
  thisChat: 'Cette discussion',
  untitled: 'Discussion sans titre',
  unavailable: 'Indisponible',
  unavailableHint:
    "Cette discussion a été supprimée. Le lien est conservé, mais aucune autre discussion n'est ouverte à sa place.",
  open: title => `Ouvrir ${title}`,
  loadFailed: 'Impossible de charger les discussions liées'
}
