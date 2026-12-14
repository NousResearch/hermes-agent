import type { PromptCacheCopy } from './types_prompt_cache'

export const ruPromptCache: PromptCacheCopy = {
  live: 'Кэш активен',
  cold: 'Кэш остыл',
  liveTitle: until =>
    `Кэш промпта активен до ${until} — следующее сообщение использует его, обойдётся дешевле и начнётся быстрее`,
  coldTitle: 'Кэш промпта остыл — следующее сообщение заново обработает весь промпт по полной цене',
  toggle: 'Кэш промпта',
  missHeading: 'Последний промах кэша',
  missNone: 'В этом чате промахов кэша пока нет.',
  missUnreported: 'Этот провайдер не сообщает о чтениях кэша, поэтому промах не виден.',
  missCounts: (expected, surprises) => `ожидаемых пересборок: ${expected} · неожиданных промахов: ${surprises}`,
  missRecached: tokens => `~${tokens} токенов повторно закэшировано из-за неожиданных промахов`,
  missScope: 'Только этот чат: субагенты и keep-alive не учитываются.',
  missCause: {
    compaction: 'сжатие контекста',
    route_change: 'смена модели или маршрута',
    new_session: 'новая сессия',
    tools_changed: 'изменился список инструментов',
    system_changed: 'изменился системный промпт',
    history_changed: 'изменились прежние сообщения',
    effort_changed: 'изменилась глубина рассуждений',
    thinking_changed: 'изменился режим размышлений',
    expired: 'кэш истёк',
    provider: 'сброшен провайдером'
  },
  missConfidence: {
    expected: 'ожидаемо',
    likely: 'вероятно',
    possible: 'возможно',
    unknown: 'причина неизвестна'
  }
}
