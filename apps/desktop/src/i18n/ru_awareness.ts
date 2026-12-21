import type { AwarenessCopy } from './types_awareness'

export const ruAwareness: AwarenessCopy = {
  watch: {
    title: 'Разрешить Hermes следить за этим',
    body: 'Hermes читает здесь новую почту, события и сообщения, чтобы сказать, что требует вашего внимания. Он никогда ничего не отправляет.',
    learnMore: 'Как работает слежение',
    switchLabel: (name: string) => `Разрешить Hermes следить за ${name}`,
    failed: 'Не удалось изменить слежение',
    statusOff: 'Выкл.',
    statusWatching: (detail: string) => `Слежение · ${detail}`,
    lastChecked: (when: string) => `проверено ${when}`,
    couldntCheck: (when: string) => `не удалось проверить ${when}`,
    lastWorked: (when: string) => `в последний раз работало ${when}`,
    notCheckedYet: 'ещё не проверялось',
    paused: 'приостановлено',
    broken: (name: string) =>
      `Hermes не смог проверить ${name}. Он попробует снова; если это повторяется, подключите заново.`,
    details: 'Подробности',
    inUseForWatching: 'Используется для слежения',
    checkedEvery: (minutes: number) => `каждые ${minutes} мин`,
    checkedFewTimesADay: 'несколько раз в день, когда вы обычно активны',
    inactive: 'не работает: его наблюдатель выключен или отсутствует',
    unmatchedGrant: (app: string, label: string) =>
      `У Hermes есть сохранённое наблюдение «${label}», которое не указывает ни на один аккаунт ${app} здесь, поэтому он не читает ни один. Остановите его, затем включите наблюдение для нужного аккаунта.`,
    stopThisWatch: 'Остановить это наблюдение',
    lastNeededYou: (reason: string) => `Последнее, что требовало вас: ${reason}`,
    lastForDigest: (reason: string) => `Последнее, отложенное в сводку: ${reason}`,
    nameFirst: (app: string) =>
      `Сначала дайте этому аккаунту имя (Переименовать в его меню), чтобы Hermes отличал его от других аккаунтов ${app}.`,
    pushArrived: (when: string) => `получено отправленное обновление ${when}`,
    noLongerConnected: 'больше не подключён',
    staleSignIn: (name: string) =>
      `Hermes следил за прежним входом в ${name}, который больше не подключён, поэтому не может его проверить. Включите наблюдение для переподключённого аккаунта, чтобы оно продолжилось.`,
    stopOld: 'Перестать следить за прежним входом',
    stoppingUnconfirmed:
      'Остановлено. Nous Portal ещё не подтвердил это; Hermes продолжает запрашивать и игнорирует всё, что ещё приходит.',
    stoppingVendorCleanup: (app: string) =>
      `Остановлено. Nous Portal завершил наблюдение; очистка на стороне ${app} ещё идёт и повторяется каждый час. Hermes игнорирует всё, что ещё приходит.`
  },
  panel: {
    title: 'Осведомлённость',
    subtitle: 'Что Hermes заметил в отслеживаемых аккаунтах.',
    empty:
      'Hermes ни за одним аккаунтом не следит. Откройте подключённое приложение и включите «Разрешить Hermes следить за этим».',
    loadFailed: 'Не удалось загрузить.',
    retry: 'Повторить',
    today: 'Сегодня',
    settings: 'Когда Hermes вмешивается',
    steppedIn: (n: number) =>
      `Сегодня Hermes вмешался ${n} ${n % 10 === 1 && n % 100 !== 11 ? 'раз' : n % 10 >= 2 && n % 10 <= 4 && (n % 100 < 12 || n % 100 > 14) ? 'раза' : 'раз'}`,
    dailyLimitReached: (n: number) => `Дневной лимит достигнут: Hermes отложил ещё ${n} для сводки`,
    itemsSorted: 'Разобрано элементов',
    costToday: 'Стоимость сегодня',
    costUnderCent: 'меньше $0,01',
    savedForDigest: 'Отложено для сводки',
    items: (count: number) =>
      count % 10 === 1 && count % 100 !== 11
        ? `${count} элемент`
        : count % 10 >= 2 && count % 10 <= 4 && (count % 100 < 10 || count % 100 >= 20)
          ? `${count} элемента`
          : `${count} элементов`,
    quietHours: 'Тихие часы',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to} (${source})`,
    quietSource: {
      activity: 'по времени, когда вы обычно активны',
      config: 'как задано в вашей конфигурации',
      default: 'обычные ночные часы'
    },
    quietHint: 'Hermes вмешивается только ради важных отправителей',
    quietNow: 'Сейчас тихие часы',
    digestAt: 'Ежедневная сводка',
    nextDigest: (when: string) => `Следующая ${when}`,
    accounts: 'Отслеживаемые аккаунты',
    sortedBy: (model: string) => `отсортировано моделью ${model}`,
    importantPeople: 'Эти люди для Hermes важны',
    importantPeopleEmpty: 'Пока никого. Hermes узнаёт это по тому, кому вы пишете и отвечаете.',
    reasons: {
      acted: (_sent: number) => 'вы быстро реагировали на уведомления Hermes о них',
      always: (_sent: number) => 'вы попросили Hermes всегда пропускать их',
      emailed: (_sent: number) => 'вы им писали',
      emailed_often: (sent: number) => `вы писали им ${sent} раз за 90 дней`,
      never: (_sent: number) => 'вы попросили Hermes не беспокоить вас из-за них',
      one_on_ones: (_sent: number) => 'у вас встречи один на один',
      recurring: (_sent: number) => 'у вас общие регулярные встречи',
      reply_hour: (_sent: number) => 'вы отвечаете в течение часа',
      reply_hours: (_sent: number) => 'вы отвечаете в течение нескольких часов',
      slack: (_sent: number) => 'вы отвечаете на их сообщения в Slack',
      starred: (_sent: number) => 'вы помечаете их письма звёздочкой'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first} и ${second}` : first),
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'вскоре после того, как обычно начинается ваш день',
      config: 'как задано в вашей конфигурации',
      default: 'пока Hermes не узнает, когда начинается ваш день'
    }
  }
}
