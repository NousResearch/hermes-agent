import type { PromptCacheCopy } from "./types_prompt_cache";

export const ruPromptCache: PromptCacheCopy = {
  live: "Кэш активен",
  cold: "Кэш остыл",
  liveTitle: (until) =>
    `Кэш промпта активен до ${until} — следующее сообщение использует его, обойдётся дешевле и начнётся быстрее`,
  coldTitle:
    "Кэш промпта остыл — следующее сообщение заново обработает весь промпт по полной цене",
  toggle: "Кэш промпта",
  unknown: "Кэш",
  unknownTitle:
    "Этот маршрут не сообщает, сколько живёт кэш промпта — откройте, чтобы увидеть последний промах",
  retentionUnknown: (retention, readTokens) =>
    `Сообщено о хранении ${retention}; срок истечения неизвестен${readTokens == null ? " · чтения кэша не сообщены" : ` · последнее чтение кэша: ${readTokens.toLocaleString()} токенов`}`,
  retentionKnown: (retention, readTokens) =>
    `Сообщено о хранении ${retention}${readTokens == null ? " · чтения кэша не сообщены" : ` · последнее чтение кэша: ${readTokens.toLocaleString()} токенов`}`,
  missHeading: "Последний промах кэша",
  missNone: "В этом чате промахов кэша пока нет.",
  missReplyUnreported: "Последний ответ не сообщил о чтениях кэша.",
  missUnreported:
    "Этот провайдер не сообщает о чтениях кэша, поэтому промах не виден.",
  missCounts: (expected, surprises) =>
    `ожидаемых пересборок: ${expected} · неожиданных промахов: ${surprises}`,
  missLastTokens: (read, written) =>
    `Прочитано ${read} · записано ${written} токенов (по данным провайдера)`,
  missWriteUnknown: "не сообщено",
  missWritten: (tokens) =>
    `${tokens} токенов записано из-за неожиданных промахов (по данным провайдера)`,
  missRecached: (tokens) =>
    `~${tokens} токенов не прочитано из кэша (оценка Hermes)`,
  scopeMain: "Область: этот чат. Keep-alive не учитываются.",
  scopeChild: "Область: этот субагент. Keep-alive не учитываются.",
  missChildren: (expected, surprises) =>
    `Субагенты: ожидаемых ${expected} · неожиданных ${surprises}`,
  missCause: {
    compaction: "сжатие контекста",
    route_change: "смена модели или маршрута",
    new_session: "новая сессия",
    tools_changed: "изменился список инструментов",
    system_changed: "изменился системный промпт",
    history_changed: "изменились прежние сообщения",
    effort_changed: "изменилась глубина рассуждений",
    thinking_changed: "изменился режим размышлений",
    expired: "кэш истёк",
    upstream_changed: "ответил другой вышестоящий сервер",
    scope_changed: "изменилась область кэша",
    unexplained: "на стороне Hermes изменений не найдено",
  },
  missConfidence: {
    expected: "ожидаемо",
    likely: "вероятно",
    possible: "возможно",
    unknown: "причина неизвестна",
  },
};
