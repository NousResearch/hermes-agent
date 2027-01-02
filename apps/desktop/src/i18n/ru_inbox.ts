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
  resultGone: 'Этого результата больше нет во «Входящих».',
  waiting: {
    title: 'Ждут вас',
    count: (count: number) => `Ждут вас: ${count}`,
    kinds: {
      approval: 'Подтверждение',
      card: 'Заблокированная карточка',
      lost_turn: 'Прерванный ход',
      question: 'Вопрос'
    },
    blocks: {
      chat: () => 'Этот чат ждёт вашего ответа',
      nothing: () => 'Чат продолжил другую работу',
      queue: (held: number) => `Этот чат остановлен. Сообщений в ожидании: ${held}`,
      task: (held: number) => `Карточка остановлена. Карточек в ожидании: ${held}`,
      turn: () => 'Текущий ход ждёт вашего ответа'
    },
    choices: {
      once: 'Разрешить один раз',
      session: 'Разрешить в этом чате',
      always: 'Разрешать всегда',
      deny: 'Отклонить',
      discard: 'Отпустить'
    },
    untitled: 'Чат без названия',
    answerLabel: 'Ваш ответ',
    openChat: 'Открыть чат',
    dismiss: 'Снять вопрос',
    alreadyAnswered: (answer: string) => `Уже есть ответ: ${answer}`,
    inChat: 'С тех пор вы писали в этом чате, поэтому вопрос закрыт. Если он ещё важен, ответьте там.',
    gone: 'Это больше не ждёт вас: ответ дан, срок истёк или чата нет.',
    answerFailed: 'Не удалось отправить ответ'
  }
}
