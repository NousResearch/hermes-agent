import type { ApprovalCopy } from './types_approval'

export const ruApproval: Partial<ApprovalCopy> = {
  gatewayDisconnected: 'Шлюз Hermes не подключён',
  sendFailed: 'Не удалось отправить ответ на подтверждение',
  run: 'Выполнить',
  command: 'Команда',
  moreOptions: 'Больше опций подтверждения',
  allowSession: 'Разрешить в этом сеансе',
  alwaysAllowMenu: 'Всегда разрешать…',
  jumpToApproval: 'Нужно подтверждение',
  reject: 'Отклонить',
  alwaysTitle: 'Всегда разрешать эту команду?',
  alwaysDescription: pattern =>
    `Это добавит паттерн «${pattern}» в ваш постоянный список разрешений (~/.hermes/config.yaml). Hermes больше не будет спрашивать о подобных командах — ни в этом сеансе, ни в будущем.`,
  alwaysAllow: 'Всегда разрешать',
  deny: 'Запретить',
  allow: 'Разрешить',
  allowHint: 'До выключения песочницы',
  denyReason: 'Причина запрета',
  denyReasonPlaceholder: 'Объясните Hermes причину (необязательно)',
  access: {
    title: 'Доступ к папке',
    readOnly: 'Только чтение',
    readWrite: 'Чтение и запись',
    timedOut: folder =>
      `Время ожидания запроса истекло — доступ к папке ${folder} не предоставлен. Попросите Hermes попробовать ещё раз.`,
    alwaysTitle: 'Всегда разрешать эту папку?',
    alwaysDescription: 'Папка добавляется в песочницу этого профиля. Hermes больше не спросит о ней ни в одном чате.'
  },
  network: {
    title: 'Доступ к сайту',
    timedOut: site =>
      `Время ожидания запроса истекло — доступ к ${site} не предоставлен. Попросите Hermes попробовать ещё раз.`,
    alwaysTitle: 'Всегда разрешать этот сайт?',
    alwaysDescription:
      'Сайт добавляется в разрешённые сайты этого профиля. Hermes больше не спросит о нём ни в одном чате.'
  },
  device: {
    badge: 'Ваш компьютер',
    badgeHint: 'Выполнено на вашем компьютере, а не на машине агента.'
  },
  runsOn: {
    device: 'Выполнится на вашем компьютере',
    deviceHint: 'Через это приложение, вне машины или песочницы агента. Разрешайте только то, что хотите сделать на этом компьютере.',
    ssh: 'Выполнится на SSH-хосте агента',
    docker: 'Выполнится в Docker-контейнере агента',
    sandbox: 'Выполнится в облачной песочнице агента',
    other: name => `Выполнится в среде ${name} агента`,
    agentHint: 'Команда может затронуть подключённые файлы.'
  },
  boundary: {
    hostLabel: 'Где',
    toolHost: 'Хост инструментов агента',
    device: 'Ваш компьютер',
    availabilityLabel: 'Доступность',
    availability: { verified: 'Проверено сейчас', configured: 'Настроено, ещё не проверено', unavailable: 'Недоступно', unknown: 'Неизвестно' },
    unavailableNotice: 'Сейчас недоступно. Команда не будет выполнена, и Hermes не выполнит её где-то ещё вместо этого.',
    filesLabel: 'Файлы',
    files: { host: 'Вся эта машина', device: 'Весь ваш компьютер', unknown: 'Не сообщается' },
    filesNone: 'Папки не подключены',
    filesMore: count => `ещё ${count}`,
    hostAccess: 'доступ к хосту включён',
    networkLabel: 'Сеть',
    network: { unrestricted: 'Без ограничений песочницы', on: 'Вкл.', off: 'Выкл.', unknown: 'Не сообщается' },
    source: { verified: 'проверено', configured: 'настроено', unknown: 'неизвестно' }
  }
}
