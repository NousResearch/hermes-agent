import type { TranslationOverrides } from './define-locale'
import { ruDesktopCommands } from './ru_desktop_commands'
import { ruSessionCommands } from './ru_session_commands'

// Shell notices (remote-display toast, butterbar, keep-awake offer), spread into ru.ts.
export const ruNotices = {
  remoteDisplayBanner: {
    message: reason =>
      `Включён программный рендеринг — обнаружен удалённый дисплей (${reason}). GPU-ускорение отключено, чтобы избежать мерцания.`
  },
  previewDraft: {
    discardTitle: 'Отменить несохранённые изменения?',
    discardBody: label => `В ${label} есть несохранённые изменения. Если их отменить, восстановить их не получится.`,
    discardConfirm: 'Отменить изменения'
  },
  butterbar: {
    goTo: (index, total) => `Показать уведомление ${index} из ${total}`,
    legal: {
      before: 'Использование Hermes Agent регулируется нашими ',
      terms: 'Условиями обслуживания',
      between: ' и ',
      privacy: 'Политикой конфиденциальности',
      after: '.'
    }
  },
  promptNotices: {
    legacySendUnconfirmed:
      'Этот сервер не смог подтвердить предыдущую отправку этого сообщения, поэтому оно, возможно, уже выполнено. Проверьте беседу, прежде чем отправлять его снова.',
    restoredDraftAttachmentsDropped:
      'Вложения из неотправленного сообщения не восстановлены. Прикрепите их снова, прежде чем отправлять его.',
    mcpReloadDeferred:
      'Чат занят: изменение MCP применится, когда завершится текущий ход и MCP будет перезагружен снова, или при повторном открытии чата',
    mcpReloadUnavailable: servers => `Не удалось подключиться: ${servers}`,
    compactedTurnUnavailable:
      'Это сообщение было сжато в краткое изложение при сжатии чата, поэтому его больше нельзя восстановить или изменить.',
    staleTurnUnavailable: 'Этого сообщения больше нет в истории этого чата.',
    sessionCommands: ruSessionCommands,
    desktopCommands: ruDesktopCommands
  },
  keepAwakeOffer: {
    title: 'Компьютер ушёл в сон, пока Hermes работал',
    message:
      'Hermes может не давать компьютеру засыпать, пока выполняется задача. Экран по-прежнему выключается, а от батареи компьютер всё равно может уснуть.',
    action: 'Не засыпать во время работы'
  },
  freePlanLimit: {
    title: 'Вы исчерпали бесплатный лимит',
    body: time =>
      (time ? `Ваш бесплатный лимит обновится в ${time}. ` : '') +
      'Тарифы от 20 долларов США в месяц включают квоту для любых моделей и доступ к Hermes в облаке. Hermes продолжит работу, даже если вы выключите компьютер.',
    status: time => (time ? `Бесплатный лимит исчерпан · Обновится в ${time}` : 'Бесплатный лимит исчерпан'),
    viewPlans: 'Посмотреть тарифы',
    sendWhenResets: 'Отправить после обновления лимита',
    sendsAt: time => `Отправка в ${time}`,
    welcomeBack: 'С возвращением! Отправить ваше предыдущее сообщение?',
    sendPrompt: 'Отправить предыдущее сообщение'
  },
  billingBlock: {
    titleNous: 'Кредиты Nous закончились',
    titleProvider: provider => `Кредиты закончились — ${provider}`,
    fallbackMessage: 'В вашем аккаунте закончились кредиты. Пополните баланс, чтобы продолжить.',
    openBilling: 'Открыть биллинг',
    addCredits: 'Пополнить кредиты',
    dismiss: 'Скрыть'
  },
  freeTier: {
    offer: {
      heading: 'Продолжайте с Hermes',
      body: 'Вы пользуетесь бесплатным лимитом. Если продолжите работать с Hermes, скоро начнёте упираться в ограничения. Войдите с бесплатной учётной записью Nous, чтобы получить больший лимит.',
      signIn: 'Войти',
      notNow: 'Не сейчас'
    }
  }
} satisfies Pick<
  TranslationOverrides,
  'remoteDisplayBanner' | 'previewDraft' | 'butterbar' | 'promptNotices' | 'keepAwakeOffer' | 'billingBlock' | 'freePlanLimit' | 'freeTier'
>
