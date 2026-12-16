import type { SpendWindowCopy } from './types_spend_window'

export const ruSpendWindow: SpendWindowCopy = {
  custom: 'Свой период',
  from: 'С',
  to: 'По',
  provider: 'Провайдер',
  source: 'Источник',
  allProviders: 'Все провайдеры',
  allSources: 'Все источники',
  export: 'Экспорт',
  exported: 'Период использования экспортирован',
  loading: 'Загрузка запросов…',
  retry: 'Повторить',
  empty: 'В этом периоде нет записанных запросов.',
  invalidRange: 'Выберите конец позже начала, не более чем через 366 дней.',
  unsupported: 'Эта версия Hermes ещё не записывает отдельные запросы. Обновите Hermes, чтобы выбирать свой период.',
  kind: 'Работа',
  requests: 'Запросы',
  input: 'Ввод',
  cacheRead: 'Чтение кэша',
  cacheWrite: 'Запись кэша',
  output: 'Вывод',
  observed: 'Списано',
  estimated: 'Оценка',
  kinds: { main: 'Чаты', child: 'Субагенты', auxiliary: 'Фоновые задачи', total: 'Итого' },
  observedHint:
    'Списано — сумма, которую сообщил провайдер; Оценка — по прайс-листу Hermes. Каждый запрос учитывается один раз.',
  attributionOff:
    'Какие результаты инструментов нёс каждый запрос, не записывается (по умолчанию выключено; данные остались бы на этом компьютере). Чтобы записывать, выполните в терминале `hermes config set privacy.local_request_attribution true`, затем смотрите `hermes insights`.',
  unrecorded: (replies, chats) =>
    `Ответов без записанного запроса в этом периоде: ${replies}, в чатах: ${chats} (активность до того, как Hermes начал записывать запросы). Они не учтены выше.`,
  unpriced: requests => `Запросов без цены для их модели: ${requests}.`,
  partial: message => `Некоторые агенты не ответили: ${message}`
}
