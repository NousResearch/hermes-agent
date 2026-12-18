import type { RelatedChatsCopy } from './types_related_chats'

export const ruRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Связанные чаты · ${goalTitle} (${count})`,
  thisChat: 'Этот чат',
  untitled: 'Чат без названия',
  unavailable: 'Недоступен',
  unavailableHint: 'Этот чат удалён. Ссылка сохранена, но вместо него другой чат не открывается.',
  open: title => `Открыть ${title}`,
  loadFailed: 'Не удалось загрузить связанные чаты',
  briefings: {
    label: (goalTitle, count) => `Сводки · ${goalTitle} (${count})`,
    resume: report => `Продолжить ${report}`,
    openNext: 'Открыть следующую сводку',
    open: report => `Открыть ${report}`,
    read: 'Прочитано',
    unread: 'Не прочитано',
    unavailable: 'Недоступно',
    openFailed: 'Не удалось открыть сводку',
    confirmFailed: 'Показано, но не удалось отметить как прочитанное.',
    notMarked: reason => `${reason} Ничего не отмечено как прочитанное.`,
    fellThrough: goalTitle => `Запрошенной сводки больше нет, поэтому открыта следующая для ${goalTitle}.`,
    viewerHint: goalTitle => `Сводка для ${goalTitle}`
  }
}
