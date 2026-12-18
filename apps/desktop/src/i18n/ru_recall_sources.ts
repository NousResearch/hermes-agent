import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const ruRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: 'Переданные источники',
  hint: 'Переданы модели для этого ответа; это не доказывает, что она их использовала. Видите только вы.',
  supplied: count => `Передано: ${count}`,
  opaque: (count, provider) => `Ещё ${count} от ${provider} (только количество)`,
  opaqueAny: count => `Ещё ${count} (только количество)`,
  open: 'Открыть',
  opening: 'Открытие…',
  unavailable: 'Больше недоступно: удалено или у вас больше нет доступа.',
  failed: 'Не удалось открыть источник',
  undated: 'дата неизвестна'
}
