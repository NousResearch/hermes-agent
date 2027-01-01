import type { TranslationOverrides } from './define-locale'

// The boot screen's copy, composed by ru.ts.
export const ruBoot = {
  boot: {
    ready: 'Hermes Desktop готов',
    loadingDesktopHeadline: 'Загрузка десктопного приложения…',
    loadingSubtitle: 'Оно откроется здесь, как только ваш агент будет готов. Это может занять некоторое время.',
    desktopBootFailedWithMessage: message => `Не удалось запустить приложение: ${message}`,
    steps: {
      connectingGateway: 'Подключение к шлюзу',
      loadingSettings: 'Загрузка настроек Hermes',
      loadingSessions: 'Загрузка последних сеансов',
      retryingRemoteBackend: 'Переподключение к удалённому бэкенду Hermes…',
      startingDesktopConnection: 'Запуск подключения приложения',
      startingHermesDesktop: 'Запуск Hermes Desktop…'
    },
    // Тексты запуска Webapp: вкладка браузера не называет десктопное приложение (lib/boot-copy).
    webapp: {
      ready: 'Hermes готов',
      loadingHeadline: 'Загрузка веб-приложения…',
      steps: {
        startingConnection: 'Запуск подключения',
        startingHermes: 'Запускаем Hermes…'
      }
    },
    errors: {
      backgroundExited: 'Фоновый процесс Hermes завершён.',
      backgroundExitedDuringStartup: 'Фоновый процесс Hermes завершился при запуске.',
      backendStopped: 'Бэкенд остановлен',
      desktopBootFailed: 'Не удалось запустить приложение',
      gatewayConnectionLost: 'Соединение с шлюзом потеряно',
      machineUpdating: machine => `Hermes на ${machine} обновляется`,
      machineUpdatingDetail: 'Чаты снова откроются, когда обновление закончится. Hermes переподключится сам.',
      gatewayStopped: machine => (machine ? `Hermes на ${machine} остановлен` : 'Hermes на этой машине остановлен'),
      gatewayStoppedDetail: 'Его остановили на той машине, поэтому сам он не запустится. Запустите его, когда понадобятся чаты.',
      startStoppedGateway: 'Запустить Hermes',
      gatewaySignInRequired: 'Требуется вход в шлюз',
      machineSignedOut: machine => `Вы вышли из системы на ${machine}`,
      ipcBridgeUnavailable: 'IPC-мост приложения недоступен.'
    },
    causes: {
      savedState: 'Эта версия Hermes не может прочитать часть сохранённой работы, поэтому не запустилась.'
    },
    failure: {
      title: 'Hermes не удалось запустить',
      description:
        'Фоновый шлюз не запустился. Попробуйте один из шагов восстановления ниже. Ничто из этого не удаляет ваши чаты и настройки.',
      remoteTitle: 'Требуется вход в удалённый шлюз',
      remoteDescription:
        'Сессия удалённого шлюза истекла. Войдите снова, чтобы переподключиться. Ничто из этого не удаляет ваши чаты и настройки.',
      retry: 'Повторить',
      repairInstall: 'Восстановить установку',
      useLocalGateway: 'Использовать локальный шлюз',
      gatewaySettings: 'Настройки шлюза',
      back: 'Назад',
      openLogs: 'Открыть журналы',
      repairHint: 'Восстановление перезапускает установщик — на чистой машине это может занять несколько минут.',
      savedStateGuide: 'Открыть руководство по восстановлению',
      savedStateHint:
        'Если вы недавно перешли на более старую версию Hermes, снова установите более новую. В противном случае восстановите чаты из копии, сделанной до обновления, следуя руководству.',
      remoteSignInHint: signInLabel =>
        `Выход из сохранённой сессии удалённого браузера, затем открытие ${signInLabel}. Чтобы перейти на встроенный бэкенд, используйте локальный шлюз.`,
      signOutAndSignIn: 'Выйти и войти',
      remoteFailureHint: 'Проверьте URL шлюза и вход в настройках шлюза или переключитесь на локальный шлюз.',
      hideRecentLogs: 'Скрыть недавние журналы',
      showRecentLogs: 'Показать недавние журналы',
      signedInTitle: 'Вы вошли в систему',
      signedInMessage: 'Переподключение к удалённому шлюзу…',
      signInIncompleteTitle: 'Вход не завершён',
      signInIncompleteMessage: 'Окно входа закрылось до завершения аутентификации.',
      signInFailed: 'Не удалось войти',
      signInToRemoteGateway: 'Войти в удалённый шлюз',
      signInWithProvider: provider => `Войти через ${provider}`,
      identityProvider: 'вашему провайдеру аутентификации'
    },
    crashNotice: {
      rendererTitle: 'Hermes перезагрузил окно',
      rendererMessage: reason =>
        `Окно неожиданно закрылось (причина по данным Chromium — ${reason}). Hermes открыл его заново. Сохранённые чаты остались на месте.`,
      killedHint:
        'Пометка «killed» означает, что работу окна принудительно завершила система или другая программа. Часто это происходит из-за нехватки памяти.',
      uncleanTitle: 'В прошлый раз Hermes завершил работу некорректно',
      uncleanMessage:
        'Возможные причины — сбой, принудительное закрытие приложения, нехватка памяти или выключение компьютера. Сохранённые чаты остались на месте. Последний ответ мог оборваться.',
      nextSteps:
        'Если это повторится, откройте журналы или выполните в терминале команду hermes debug share --local. Перед отправкой отчёта в поддержку проверьте содержимое и удалите личные данные. Это уведомление ничего не отправляет.',
      openLogs: 'Открыть журналы',
      getHelp: 'Получить помощь'
    }
  }
} satisfies Pick<TranslationOverrides, 'boot'>
