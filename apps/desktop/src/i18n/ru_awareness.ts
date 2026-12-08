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
    inUseForWatching: 'Используется для слежения'
  },
  panel: {
    title: 'Осведомлённость',
    subtitle: 'Что Hermes заметил в отслеживаемых аккаунтах.',
    empty:
      'Hermes ни за одним аккаунтом не следит. Откройте подключённое приложение и включите «Разрешить Hermes следить за этим».',
    loadFailed: 'Не удалось загрузить.',
    retry: 'Повторить',
    today: 'Сегодня',
    settings: 'Настройки',
    steppedIn: 'Сколько раз Hermes вмешался',
    steppedInValue: (used: number, cap: number) => `${used} из ${cap} сегодня`,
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
    quietFrom: 'С',
    quietTo: 'До',
    quietHint: 'Hermes вмешивается только ради важных отправителей',
    quietNow: 'Сейчас тихие часы',
    dailyCap: 'Не больше в день',
    dailyCapHint: 'Всё сверх этого Hermes откладывает для сводки',
    digestAt: 'Ежедневная сводка',
    nextDigest: (when: string) => `Следующая ${when}`,
    accounts: 'Отслеживаемые аккаунты',
    saved: 'Сохранено',
    saveFailed: 'Не удалось сохранить'
  }
}
