export const ruUpdateWait = {
  preflightHeading: (count: number) =>
    count === 1 ? 'Выполняется 1 активная задача' : `Выполняется активных задач: ${count}`,
  preflightBody:
    'Активная работа никогда не прерывается. Обновление дождётся её завершения перед перезапуском.',
  preflightErrorHeading: 'Не удалось проверить активные задачи',
  retryCheck: 'Повторить проверку',
  updateWhenIdle: 'Обновить после завершения',
  waitingTitle: 'Ожидание завершения активной работы',
  waitingBody: 'Активная работа не прерывается. Обновление продолжится автоматически после её завершения.',
  waitingCountdown: (remaining: string) => `Окно ожидания: осталось ${remaining}`,
  waitingForAnswer: 'Ждёт вашего ответа',
  openChat: 'Открыть чат',
  continueInBackground: 'Продолжить в фоне',
  cancelUpdate: 'Отменить обновление',
  cancelling: 'Отмена…',
  cancelUnavailable: 'Обновление уже начало применяться и не может быть отменено.',
  forceAction: 'Остановить работу и обновить сейчас',
  forceConfirmTitle: 'Остановить активную работу и обновить сейчас?',
  forceConfirmBody: (count: number) =>
    count === 1
      ? 'Это прервёт 1 выполняющуюся задачу, чтобы бэкенд мог сразу перезапуститься.'
      : `Это прервёт выполняющиеся задачи (${count}), чтобы бэкенд мог сразу перезапуститься.`,
  forceConfirmAction: 'Остановить и обновить',
  forcing: 'Остановка активной работы…',
  keepWaiting: 'Продолжать ждать',
  pillHint: (count: number) => (count > 0 ? `ожидание · ${count}` : 'ожидание'),
  pillTooltip: (count: number) =>
    count === 1
      ? 'Обновление бэкенда ждёт 1 активную задачу — нажмите, чтобы посмотреть'
      : `Обновление бэкенда ждёт активные задачи (${count}) — нажмите, чтобы посмотреть`,
  kindChat: 'Активный чат',
  kindRoutine: 'Запущенная рутина',
  kindSubagent: 'Субагент',
  kindProcess: 'Фоновая команда',
  kindWork: 'Активная задача'
}
