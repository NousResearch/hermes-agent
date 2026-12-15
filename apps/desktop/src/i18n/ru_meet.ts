import type { MeetCopy } from './types_meet'

export const ruMeet = {
  menuItem: 'Заметки встречи…',
  title: 'Заметки встречи',
  description:
    'Заметки без бота для разговора в комнате. Ничего не записывается, не устанавливается и не отправляется, пока вы не начнёте, а заметки никогда не отправляются автоматически.',
  modesHeading: 'Способы вести заметки',
  modes: {
    typedNotes: 'Заметки вручную',
    localMic: 'Микрофон, расшифровка на этом устройстве',
    localCall: 'Звук онлайн-звонка',
    cloudTranscription: 'Облачная расшифровка',
    joiningBot: 'Бот встречи'
  },
  destination: {
    thisDevice: 'Остаётся на этом устройстве',
    externalService: 'Отправляется во внешний сервис',
    meetingParticipants: 'Подключается к встрече как видимый участник'
  },
  permission: {
    microphone: 'Микрофон',
    systemAudio: 'Системный звук',
    meetingAdmission: 'Допуск на встречу',
    externalAccount: 'Внешний аккаунт'
  },
  permissionsNone: 'Разрешения не нужны',
  providerLabel: (name: string) => `Использует ${name}`,
  reason: {
    localTranscriptionUnverified: 'Выкл.: нельзя подтвердить, что расшифровка остаётся на этом устройстве',
    noLocalRecorder: 'Выкл.: в Hermes пока нет записи встреч на устройстве',
    transcriptionOnGateway: 'Выкл.: расшифровка выполняется на шлюзе Hermes, а не на этом устройстве',
    transcriptionHosted: 'Выкл.: расшифровка использует облачный сервис',
    noCallCapturePlugin: 'Выкл.: нет установленного плагина, записывающего звук звонка',
    callCaptureInPlugin: (name: string) => `Запустите из ${name}`,
    cloudOffByDefault: 'Выкл.: облачная расшифровка отсюда никогда не запускается',
    botOffByDefault: 'Выкл.: отсюда бот не подключается к встречам'
  },
  settingHeading: 'Где все участники?',
  settingInRoom: 'Все здесь, в комнате',
  settingRemote: 'Кто-то подключается удалённо',
  settingUnsure: 'Не уверен',
  consentLabel: 'Все присутствующие согласились на заметки',
  refusal: {
    notInRoom: 'Здесь запускаются только очные заметки. При удалённом или неясном формате ничего не запускается.',
    noConsent: 'Перед началом подтвердите, что все согласились.',
    modeUnavailable: 'Этот способ вести заметки недоступен.',
    ownerChanged: 'Профиль изменился после подтверждения. Подтвердите снова.',
    providerChanged: 'Сервис расшифровки изменился после подтверждения. Подтвердите снова.',
    audioNotReady: 'Перед записью завершите проверку звука.'
  },
  testMic: 'Проверить микрофон',
  micWorksRecordingOff: (reason: string) => `Микрофон работает. Запись остаётся выключенной — ${reason}`,
  start: 'Начать заметки',
  notesHeading: 'Заметки',
  notesPlaceholder: 'Пишите заметки здесь. Они остаются на этом устройстве.',
  notesUnsent: 'Никуда не отправлены. Скопируйте, когда будете готовы.',
  copyNotes: 'Скопировать заметки',
  discardNotes: 'Удалить заметки',
  ownerLocked: (owner: string) => `Эти заметки принадлежат профилю ${owner}. Переключитесь на него, чтобы их увидеть.`
} satisfies MeetCopy
