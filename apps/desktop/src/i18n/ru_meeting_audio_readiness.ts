import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

export const ruMeetingAudioReadiness: TranslationOverride<Translations['meetingAudioReadiness']> = {
  title: 'Проверка звука встречи',
  modeOnline: 'Онлайн-звонок',
  modeInPerson: 'Заметки при личной встрече',
  micLabel: 'Ваш микрофон',
  systemLabel: 'Другие участники (системный звук)',
  micIdle: 'Ещё не проверен',
  micRequesting: 'Ожидание разрешения на микрофон…',
  micMeasuring: 'Слушаем несколько секунд — скажите что-нибудь',
  micHeard: 'Микрофон улавливает звук',
  micSilent: 'Звук не обнаружен. Проверьте устройство ввода или кнопку отключения звука.',
  micDenied: 'Доступ к микрофону запрещён',
  micNoDevice: 'Микрофон не найден',
  micInUse: 'Микрофон занят другим приложением',
  micUnsupported: 'Доступ к микрофону здесь недоступен',
  micPermissionTimeout: 'Нет ответа на запрос разрешения. Повторите проверку, когда будете готовы.',
  micInterrupted: 'Проверка остановлена до завершения',
  micError: 'Не удалось проверить микрофон',
  systemUnknown: 'Ни один способ записи не может подтвердить звук собеседников',
  systemUnavailable: 'Звук собеседников недоступен',
  systemDenied: 'Доступ к системному звуку запрещён',
  systemVerified: 'Звук собеседников подтверждён способом записи',
  overallReady: 'Готово к записи',
  overallChecking: 'Проверка…',
  overallNeedsMicCheck: 'Проверьте микрофон перед записью',
  overallMicUnavailable: 'Микрофон недоступен',
  overallRemoteAudioUnavailable:
    'Не готово: будет записана только ваша сторона. Ни один доступный способ не позволяет слышать других участников.',
  overallNeedsConfirmation: 'Подтвердите запись только с микрофона, чтобы продолжить',
  testMic: 'Проверить микрофон',
  retestMic: 'Проверить снова',
  cancelTest: 'Остановить проверку',
  dismiss: 'Закрыть',
  confirmMicOnly: 'Записывать только с моего микрофона (все в одной комнате)',
  privacyNote:
    'Проверка лишь несколько секунд измеряет громкость. Ничего не записывается, не сохраняется и не загружается.',
  levelLabel: 'Уровень микрофона'
}
