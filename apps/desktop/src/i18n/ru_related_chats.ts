import type { RelatedChatsCopy } from './types_related_chats'

export const ruRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Связанные чаты · ${goalTitle} (${count})`,
  thisChat: 'Этот чат',
  untitled: 'Чат без названия',
  unavailable: 'Недоступен',
  unavailableHint: 'Этот чат удалён. Ссылка сохранена, но вместо него другой чат не открывается.',
  open: title => `Открыть ${title}`,
  loadFailed: 'Не удалось загрузить связанные чаты',
  priorityLabel: groupTitle => `Приоритет · ${groupTitle}`,
  priorityTopLevel: 'Цели верхнего уровня',
  priorityHint: 'Перетащите или нажмите Alt+Вверх / Alt+Вниз, чтобы упорядочить цели',
  priorityRow: (goalTitle, rank, count) => `${goalTitle}, ${rank} из ${count}`,
  priorityReloaded: 'Порядок изменился в другом месте и был перезагружен. Повторите попытку.',
  priorityFailed: 'Не удалось сохранить новый порядок; показан сохранённый.'
}
