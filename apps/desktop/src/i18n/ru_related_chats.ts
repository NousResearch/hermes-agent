import type { RelatedChatsCopy } from './types_related_chats'

export const ruRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Связанные чаты · ${goalTitle} (${count})`,
  thisChat: 'Этот чат',
  untitled: 'Чат без названия',
  unavailable: 'Недоступен',
  unavailableHint: 'Этот чат удалён. Ссылка сохранена, но вместо него другой чат не открывается.',
  open: title => `Открыть ${title}`,
  loadFailed: 'Не удалось загрузить связанные чаты'
}
