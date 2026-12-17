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
  spoken: {
    asksCommand: who => `${who} просит выполнить команду`,
    asksAccess: who => `${who} просит доступ к папке`,
    asksNetwork: who => `${who} просит доступ к сайту`,
    position: (index, total) => `${index} из ${total}`,
    needed: card => `Требуется подтверждение: ${card}`,
    runLasts: run => `«${run}» разрешает только в этот раз.`,
    allowLasts: (allow, until) => `«${allow}»: ${until}.`,
    approvedOnce: target => `Разрешено один раз: ${target}`,
    allowed: target => `Разрешено: ${target}`,
    allowedSession: target => `Разрешено для этой сессии: ${target}`,
    alwaysAllowed: target => `Разрешено всегда: ${target}`,
    rejected: target => `Отклонено: ${target}`,
    denied: target => `Запрещено: ${target}`
  },
  device: {
    badge: 'Ваш компьютер',
    badgeHint: 'Выполнено на вашем компьютере, а не на машине агента.'
  }
}
