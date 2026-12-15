import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const ruSuggestionOffers: SuggestionOffersCopy = {
  title: 'Предложения',
  stepLine: 'Разовый шаг. Открывает черновик, который вы отправляете сами.',
  jobLine: (schedule: string) => `Повторяется по расписанию: ${schedule}`,
  forGoal: (goal: string) => `Для вашей цели: ${goal}`,
  openDraft: 'Открыть черновик',
  schedule: 'Запланировать',
  dismiss: 'Скрыть',
  showAll: (count: number) => `Показать все (${count})`,
  showFewer: 'Показать меньше',
  draftReady: 'Черновик в поле сообщения. Отредактируйте и отправьте или очистите, чтобы отменить. Ничего не запущено.',
  scheduled: (title: string) => `«${title}» настроено. Будет выполняться по расписанию.`,
  dismissFailed: 'Не удалось скрыть предложение. Попробуйте ещё раз.',
  acceptFailed: 'Не удалось открыть предложение. Попробуйте ещё раз.'
}
