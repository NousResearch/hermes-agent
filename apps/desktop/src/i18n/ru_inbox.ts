import type { InboxCopy } from './types_inbox'

export const ruInbox: InboxCopy = {
  fromChat: 'В вашем чате',
  messageGone: 'Этого сообщения больше нет в чате. Возможно, его удалили или сжали в сводку.',
  openFailed: 'Не удалось открыть этот чат',
  hermesEntry: 'Hermes',
  hermesEntryHint: 'Ваш постоянный чат',
  title: 'Входящие',
  unreadCount: (count: number) => `Непрочитанных: ${count}`,
  loading: 'Загрузка входящих…',
  loadFailed: 'Не удалось загрузить входящие',
  emptyTitle: 'Результатов пока нет',
  emptyDesc:
    'Сообщения от Hermes и ваших ботов, а также результаты, которые сюда присылают запланированные задачи. Доставку и последние запуски задачи смотрите в разделе «Запланированные задачи».',
  running: 'Выполняется',
  unread: 'Не прочитано',
  noPreview: 'Завершено без ответа.',
  refresh: 'Обновить',
  refreshing: 'Обновление…',
  markReadFailed: 'Не удалось отметить результат как прочитанный',
  newResultsTitle: (count: number) => `Новых результатов запланированных задач: ${count}`,
  newResultsBody: 'Откройте «Входящие», чтобы прочитать их.'
}
