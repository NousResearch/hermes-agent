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
    `Непрочитано: ${unread} · на проверку: ${needsReview} · хранится: ${kept}`,
  alertNotOpenedTitle: 'Не удалось открыть этот результат',
  alertResultRemoved: 'Этот результат удалён. Вместо него открыты входящие его агента.',
  alertOtherOwner: (profile: string) => `Этот результат принадлежит агенту ${profile}. Переключитесь на него, чтобы открыть результат.`,
  alertUnavailable: 'Сейчас не удалось проверить результат. Вместо него открыты входящие.'
}
