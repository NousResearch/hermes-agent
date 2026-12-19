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
  today: 'Сегодня',
  earlier: 'Ранее',
  saveAsChat: 'Сохранить как чат',
  openSaved: 'Открыть сохранённый чат',
  askFollowUp: 'Задать вопрос',
  openFollowUp: 'Открыть продолжение',
  keepFailed: 'Не удалось сохранить результат',
  savedNotice: 'Сохранено как чат. Он останется, когда результат уйдёт из «Сегодня».'
}
