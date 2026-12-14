import type { RelatedChatsCopy } from './types_related_chats'

export const esRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Chats relacionados · ${goalTitle} (${count})`,
  thisChat: 'Este chat',
  untitled: 'Chat sin título',
  unavailable: 'No disponible',
  unavailableHint: 'Este chat se eliminó. El vínculo se conserva, pero no se abre otro chat en su lugar.',
  open: title => `Abrir ${title}`,
  loadFailed: 'No se pudieron cargar los chats relacionados'
}
