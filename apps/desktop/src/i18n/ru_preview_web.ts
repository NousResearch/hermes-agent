import type { TranslationOverride } from '@hermes/shared/i18n'

import { RU_NOUN } from './ru_plural'
import type { Translations } from './types'

// The in-app browser pane's copy (`preview.web`), composed by ru.ts.
export const ruPreviewWeb: TranslationOverride<Translations['preview']['web']> = {
  embeddedPreviewHint:
    'Некоторые сайты блокируют встроенный предпросмотр. Откройте исходную страницу во вкладке браузера.',
  appFailedToBoot: 'Приложение предпросмотра не запустилось',
  serverNotFound: 'Сервер не найден',
  siteSignInTitle: 'Вход на этот сайт',
  siteSignInBody: 'Этот сайт запрашивает имя пользователя и пароль. Запрос исходит от сайта, а не от Hermes.',
  siteSignInUser: 'Имя пользователя',
  siteSignInPassword: 'Пароль',
  siteSignInRetry: 'Сайт не принял это имя пользователя и пароль. Попробуйте ещё раз.',
  siteSignInSubmit: 'Войти',
  siteSignInPopup: 'Запрос исходит от окна, которое открыла эта страница.',
  leaveTitle: 'Покинуть эту страницу?',
  commentsAdded: (count, chat) =>
    count === 1 ? `Комментарий добавлен в «${chat}»` : `Комментарии (${count}) добавлены в «${chat}»`,
  leaveAsk: {
    back: 'Если вернуться назад, введённое на этой странице может пропасть.',
    chat: 'Если удалить этот чат, его страница закроется, и введённое на ней может пропасть.',
    close: 'Если закрыть эту вкладку, введённое на этой странице может пропасть.',
    forward: 'Если перейти вперёд, введённое на этой странице может пропасть.',
    move: 'Страница загрузится заново в другом окне, и введённое на ней может пропасть.',
    open: address => `Если открыть ${address}, введённое на этой странице может пропасть.`,
    reload: 'Если перезагрузить страницу, введённое на ней может пропасть.'
  },
  leaveConfirm: 'Покинуть',
  leaveGone: 'Страницы, на которую вы переходили, больше нет в истории этой вкладки. Вы остались на той же странице.',
  printPart: 'Эта страница печатает только свою часть, Hermes так не умеет. Откройте её в браузере, чтобы напечатать.',
  printFailed: 'Не удалось напечатать страницу',
  leaveStay: 'Остаться',
  permissionAsk: {
    camera: 'Этот сайт хочет использовать камеру.',
    microphone: 'Этот сайт хочет использовать микрофон.',
    both: 'Этот сайт хочет использовать камеру и микрофон.'
  },
  permissionAllow: 'Разрешить',
  permissionBlock: 'Заблокировать',
  permissionLasts: 'Разрешение действует для этого сайта, пока вы не закроете приложение.',
  permissionSystemRefused:
    'Этот компьютер не разрешает Hermes использовать камеру или микрофон. Разрешите это в настройках конфиденциальности системы и перезагрузите страницу.',
  captureAway: {
    camera: (site: string) => `${site} может использовать камеру`,
    microphone: (site: string) => `${site} может использовать микрофон`,
    both: (site: string) => `${site} может использовать камеру и микрофон`
  },
  captureShow: 'Показать страницу',
  captureEnd: 'Остановить',
  captureStop: {
    camera: 'Эта страница может использовать камеру. Нажмите, чтобы остановить это и перезагрузить страницу.',
    microphone: 'Эта страница может использовать микрофон. Нажмите, чтобы остановить это и перезагрузить страницу.',
    both: 'Эта страница может использовать камеру и микрофон. Нажмите, чтобы остановить это и перезагрузить страницу.'
  },
  certificateTitle: 'Сертификат этого сайта не является доверенным',
  certificateBody: 'На этом компьютере ничто не подтверждает подлинность сайта, поэтому страница не открыта.',
  certificateLocalBody:
    'На этом компьютере ничто не подтверждает этот сертификат. Это обычно для сервера на вашем компьютере или в вашей сети. Открывайте, только если знаете этот сервер; разрешение действует до выхода из приложения.',
  certificateOpenAnyway: 'Всё равно открыть',
  remoteLoopback:
    'Этот адрес указывает на машину, на которой работает ваш агент, а не на эту. Панель браузера загружает страницы локально, поэтому для удалённого dev-сервера нужен порт-форвардинг или доступный hostname.',
  failedToLoad: 'Не удалось загрузить предпросмотр',
  tryAgain: 'Попробовать снова',
  restarting: 'Hermes перезапускается...',
  askRestart: 'Попросить Hermes перезапустить сервер',
  lookingRestart: taskId => `Hermes ищет сервер предпросмотра для перезапуска (${taskId})`,
  restartingTitle: 'Перезапуск сервера предпросмотра',
  restartingMessage: 'Hermes работает в фоне. Следите за прогрессом в консоли предпросмотра.',
  startRestartFailed: message => `Не удалось запустить перезапуск сервера: ${message}`,
  restartFailed: 'Перезапуск сервера не удался',
  hideConsole: 'Скрыть консоль предпросмотра',
  showConsole: 'Показать консоль предпросмотра',
  hideDevTools: 'Скрыть DevTools предпросмотра',
  openDevTools: 'Открыть DevTools предпросмотра',
  zoom: 'Масштаб',
  zoomIn: 'Увеличить',
  annotateLost:
    'Страница не сообщила, где это находится, поэтому комментарий не создан. Попробуйте выбрать что-нибудь рядом.',
  zoomOut: 'Уменьшить',
  resetZoom: (percent: number) => `Сбросить масштаб (${percent}%)`,
  goBack: 'Назад',
  goForward: 'Вперёд',
  ublockDashboard: 'uBlock Origin Lite включён — открыть управление',
  ublockPopup: 'Открыть управление uBlock Origin Lite',
  ublockPopupBlockedRequests: count => `Открыть управление uBlock Origin Lite — заблокировано запросов на странице: ${count}`,
  ublockPopupFailed: 'Не удалось открыть управление uBlock',
  ublockPopupRetry: 'Повторить открытие управления uBlock',
  expand: 'На всю рабочую область',
  restoreSize: 'Вернуть размер',
  reload: 'Перезагрузить страницу',
  address: 'Адрес',
  addressPlaceholder: 'Введите запрос или адрес',
  stopLoading: 'Остановить загрузку',
  searchWeb: text => `Искать «${text}» в интернете`,
  recentPages: 'Недавние страницы',
  clearRecentPages: 'Очистить всё',
  removeRecentPage: page => `Убрать ${page}`,
  blankPageBody: 'Введите адрес выше, чтобы просматривать, или попросите Hermes открыть страницу.',
  finishedRestarting: message => `Hermes завершил перезапуск сервера предпросмотра${message ? `: ${message}` : ''}`,
  failedRestarting: message => `Перезапуск сервера не удался: ${message}`,
  unknownError: 'неизвестная ошибка',
  restartedTitle: 'Сервер предпросмотра перезапущен',
  reloadingNow: 'Перезагружаем предпросмотр.',
  restartFailedTitle: 'Перезапуск предпросмотра не удался',
  restartFailedMessage: 'Hermes не смог перезапустить сервер.',
  stillWorking:
    'Hermes всё ещё работает, но результата перезапуска пока нет. Команда сервера может выполняться в foreground.',
  workspaceReloading: 'Рабочее пространство изменилось, перезагружаем предпросмотр',
  fileChanged: url => `Файл изменился, перезагружаем предпросмотр: ${url}`,
  filesChanged: (count, url) =>
    `${count} ${RU_NOUN(count, 'изменение файла', 'изменения файла', 'изменений файла')}, перезагружаем предпросмотр: ${url}`,
  watchFailed: message => `Не удалось отслеживать файл предпросмотра: ${message}`,
  moduleMimeDescription:
    'Модульные скрипты раздаются с неверным MIME-типом. Обычно это значит, что статический файл-сервер раздаёт Vite/React-приложение вместо dev-сервера проекта.',
  loadFailedConsole: (code, message) => `Не удалось загрузить${code ? ` (${code})` : ''}: ${message}`,
  unreachableDescription: 'Страница предпросмотра недоступна.',
  openTarget: url => `Открыть ${url}`,
  fallbackTitle: 'Предпросмотр',
  vaultFill: 'Подставить сохранённый вход',
  vaultTitle: site => `Сохранённые входы для ${site}`,
  vaultLoading: 'Загрузка сохранённых входов…',
  vaultEmpty: 'Для этого сайта нет сохранённого входа',
  vaultUnlock: name => `Разблокировать ${name}`,
  vaultOpenSettings: 'Открыть настройки хранилища учётных данных',
  vaultFilled: label => `${label}: данные подставлены. Проверьте форму и войдите.`,
  vaultFillFailed: 'Не удалось подставить вход',
  vaultLoadFailed: 'Не удалось загрузить сохранённые входы',
  vaultPageNotReady: 'Страница ещё загружается. Повторите, когда загрузка завершится.'
}
