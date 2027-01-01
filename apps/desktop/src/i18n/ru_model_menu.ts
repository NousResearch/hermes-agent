export const ruModelMenu = {
  pickDeferred: (model: string) => `${model} применится со следующего сообщения`,
  search: 'Поиск моделей',
  noModels: 'Модели не найдены',
  editModels: 'Изменить модели…',
  followDefault: 'Использовать модель по умолчанию из настроек',
  refreshModels: 'Обновить модели',
  refreshModelsUpdated: 'Список моделей обновлён.',
  refreshModelsUnchanged: 'В списке моделей нет изменений.',
  refreshModelsFailed: 'Не удалось обновить список моделей.',
  refreshModelsUnreachable: (names: string) => `Не удалось подключиться: ${names}`,
  refreshModelsFallback: (names: string) => `Список недоступен: ${names}`,
  catalogStatus: {
    fallback: 'Не удалось загрузить актуальный список. Некоторые встроенные модели могут быть недоступны.',
    pending: 'Проверяем доступные модели. Список может измениться.'
  },
  favorites: 'Избранное',
  addFavorite: 'Добавить в избранное',
  removeFavorite: 'Убрать из избранного',
  favoriteShortcut: '⇧ Клик',
  fast: 'Быстрая',
  free: 'бесплатно',
  cacheRead: 'чтение из кэша',
  priceTitle: (input: string, output: string, cache: string) =>
    `Вход ${input}/Mtok · Выход ${output}/Mtok` + (cache ? ` · Чтение из кэша ${cache}/Mtok` : ''),
  localSetup: {
    title: 'Запуск локально · бесплатно, приватно',
    text: (model: string, size: string) => `${model} подходит для этого компьютера · загрузка ${size}`,
    action: 'Настроить'
  },
  limited: 'Лимит',
  limitedUntil: (time: string) => `Лимит до ${time}`,
  limitedTip: (provider: string, time: null | string) =>
    time
      ? `${provider} исчерпал лимит использования. Он сбросится в ${time}; модель на потом можно выбрать уже сейчас.`
      : `${provider} исчерпал лимит использования. Модель на время после сброса можно выбрать уже сейчас.`,
  modelResets: (time: string) => `снова в ${time}`,
  modelLimitedTip: (time: string) =>
    `Эта модель исчерпала собственный лимит и вернётся в ${time}. Остальные модели здесь работают.`,
  allowanceUsed: (percent: string) => `${percent}% использовано`,
  allowanceRemaining: (percent: string) => `${percent}% осталось`,
  modelShares: 'Доля использования по моделям',
  usageUnavailable: 'Данные об использовании временно недоступны',
  usageLastKnown: (percent: number, ago: string) => `Осталось ${percent}%, данные ${ago}`,
  usageLeft: (percent: number, time: null | string) =>
    time ? `Осталось ${percent}% · сброс в ${time}` : `Осталось ${percent}%`,
  poolAccounts: (count: number) => `Аккаунтов: ${count}`,
  poolLimited: (limited: number, total: number) => `Лимит у ${limited}/${total} аккаунтов`,
  poolAccount: (number: number) => `Аккаунт ${number}`,
  poolUnknown: 'Данные об использовании недоступны',
  sessionExpired: 'Сеанс истёк',
  sessionExpiredDetail: 'Срок действия сеанса истёк. Подключитесь заново, чтобы продолжить.',
  signInExpired: (provider: string) => (provider ? `Срок действия входа в ${provider} истёк` : 'Срок действия входа истёк'),
  poolUnavailable: 'Войдите снова',
  usageTip: (provider: string) => `${provider} почти исчерпал лимит использования.`,
  usageWindow: (label: string, percent: number, time: null | string) =>
    time ? `${label}: осталось ${percent}%, сброс в ${time}` : `${label}: осталось ${percent}%`
}
