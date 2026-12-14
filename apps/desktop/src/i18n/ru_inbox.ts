import type { InboxCopy } from './types_inbox'

export const ruInbox: InboxCopy = {
  title: 'Входящие',
  unreadCount: (count: number) => `Непрочитанных: ${count}`,
  loading: 'Загрузка входящих…',
  loadFailed: 'Не удалось загрузить входящие',
  emptyTitle: 'Результатов пока нет',
  emptyDesc:
    'Здесь показаны результаты, которые запланированные задачи этого профиля отправляют во «Входящие». Настройки доставки и последние запуски задачи смотрите в разделе «Запланированные задачи».',
  running: 'Выполняется',
  unread: 'Не прочитано',
  noPreview: 'Завершено без ответа.',
  refresh: 'Обновить',
  refreshing: 'Обновление…',
  markReadFailed: 'Не удалось отметить результат как прочитанный',
  newResultsTitle: (count: number) => `Новых результатов запланированных задач: ${count}`,
  newResultsBody: 'Откройте «Входящие», чтобы прочитать их.',
  needsReview: 'Нужна проверка',
  markReviewed: 'Отметить как проверенное',
  reopen: 'Открыть снова',
  reviewFailed: 'Не удалось сохранить проверку',
  archived: 'В архиве',
  older: 'Показать более ранние результаты',
  olderFailed: 'Не удалось загрузить более ранние результаты',
  summary: (unread: number, needsReview: number, kept: number) =>
    `Непрочитано: ${unread} · на проверку: ${needsReview} · хранится: ${kept}`
}
