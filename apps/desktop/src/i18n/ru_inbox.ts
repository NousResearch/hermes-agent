import type { InboxCopy } from './types_inbox'

export const ruInbox: InboxCopy = {
  title: 'Входящие',
  unreadCount: (count: number) => `Непрочитанных: ${count}`,
  loading: 'Загрузка входящих…',
  loadFailed: 'Не удалось загрузить входящие',
  unsupported:
    'Hermes, к которому подключено приложение, не предоставляет входящие. Если это старая версия, обновите её и повторите попытку.',
  emptyTitle: 'Результатов пока нет',
  emptyDesc:
    'Здесь показаны результаты, которые запланированные задачи отправляют во «Входящие». Настройки доставки и последние запуски задачи смотрите в разделе «Запланированные задачи».',
  running: 'Выполняется',
  all: 'Все',
  unread: 'Не прочитано',
  caughtUp: 'Всё прочитано',
  showAll: 'Показать все результаты',
  earlierResults: (count: number) => `Более ранних результатов: ${count}`,
  failedCount: (count: number) => `С ошибкой: ${count}`,
  runningCount: (count: number) => `Выполняется: ${count}`,
  noPreview: 'Завершено без ответа.',
  rowActions: (name: string) => `Действия: ${name}`,
  refresh: 'Обновить',
  refreshing: 'Обновление…',
  markReadFailed: 'Не удалось отметить результат как прочитанный',
  markAllReadFailed: 'Не удалось отметить все результаты как прочитанные',
  newResultsTitle: (count: number) => `Новых результатов запланированных задач: ${count}`,
  newResultsBody: 'Откройте «Входящие», чтобы прочитать их.',
  resultGone: 'Этого результата больше нет во «Входящих».'
}
