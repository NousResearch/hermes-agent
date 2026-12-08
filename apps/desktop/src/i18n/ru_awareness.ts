import type { AwarenessCopy } from './types_awareness'

export const ruAwareness: AwarenessCopy = {
  watch: {
    title: 'Разрешить Hermes следить за этим',
    body: 'Hermes читает здесь новую почту, события и сообщения, чтобы сказать, что требует вашего внимания. Он никогда ничего не отправляет.',
    learnMore: 'Как работает слежение',
    switchLabel: (name: string) => `Разрешить Hermes следить за ${name}`,
    turnedOn: (name: string) => `Hermes следит за ${name}`,
    turnedOff: (name: string) => `Hermes больше не следит за ${name}`,
    failed: 'Не удалось изменить слежение',
    broken: (error: string) => `Hermes не смог проверить этот аккаунт: ${error}`,
    lastChecked: (when: string) => `Последняя проверка ${when}`,
    notCheckedYet: 'Ещё не проверялся',
    paused: 'Приостановлено'
  },
  panel: {
    title: 'Осведомлённость',
    subtitle: 'Что сделало слежение за вашими аккаунтами за последние 24 часа.',
    empty:
      'Hermes ни за одним аккаунтом не следит. Откройте подключённое приложение и включите «Разрешить Hermes следить за этим».',
    loadFailed: 'Не удалось загрузить состояние.',
    retry: 'Повторить',
    wakes: 'Пробуждений сегодня',
    wakesValue: (used: number, cap: number) => `${used} из ${cap}`,
    triage: 'Вызовы сортировки',
    cost: 'Стоимость',
    waiting: 'Ждут сводки',
    quietHours: 'Тихие часы',
    quietFrom: 'С',
    quietTo: 'До',
    quietNow: 'Сейчас тихие часы',
    dailyCap: 'Пробуждений в день',
    digestAt: 'Ежедневная сводка',
    nextDigest: (when: string) => `Следующая ${when}`,
    accounts: 'Отслеживаемые аккаунты',
    saved: 'Сохранено',
    saveFailed: 'Не удалось сохранить'
  }
}
