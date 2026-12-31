import type { TranslationOverrides } from './define-locale'

type SettingsOverrides = NonNullable<TranslationOverrides['settings']>

/** Russian copy for the plugin settings surfaces: Settings ▸ Plugins pages and
 *  the Desktop plugin install flow. */
export const ruPluginSettings = {
  pluginPages: {
    blurb:
      'Параметры, которые добавляют установленные плагины. У каждого плагина своя страница, у некоторых есть подстраницы.',
    empty: 'Пока ни у одного плагина нет настроек.',
    manage: 'Управление плагинами',
    agentSettings: 'Настройки агента',
    pageCount: (n: number) => `Страниц: ${n}`,
    missing: 'У этого плагина нет страницы настроек. Возможно, он отключён или удалён.'
  },
  plugins: {
    title: 'Плагины приложения',
    openFolder: 'Открыть папку плагинов приложения',
    rescan: 'Пересканировать',
    reveal: 'Показать в файловом менеджере',
    failed: 'ошибка',
    kinds: { bundled: 'встроенный', disk: 'на диске', runtime: 'динамический' },
    installModal: {
      installFromGit: 'Установить из Git',
      reviewRepository: 'Посмотреть репозиторий',
      repoPlaceholder: 'https://github.com/owner/repo',
      runInBackground: 'Выполнять в фоне',
      title: 'Установка плагина',
      description: 'Перед установкой посмотрите, что содержит этот репозиторий.',
      repoLabel: 'Репозиторий',
      includesHeading: 'Состав пакета',
      agentLabel: 'Плагин агента',
      desktopLabel: 'UI приложения',
      profileLabel: 'Установить для профиля',
      agentTargetLocal: (profile, dir) => `Устанавливается в локальный бэкенд ${profile} (${dir})`,
      agentTargetRemote: profile => `Устанавливается в подключённый бэкенд ${profile}`,
      desktopTarget: 'Устанавливается в локальную папку desktop-plugins этого приложения',
      desktopTargetFromPackage: 'Загружается в это приложение из пакета выше — одинаково для всех профилей',
      desktopOnlyNote: 'Пакеты только для приложения не устанавливают плагин агента.',
      insecureWarning:
        'Этот URL использует небезопасную или локальную схему. Для боевой установки предпочитайте https:// или git@.',
      securityIntro:
        'Устанавливайте только из проверенных источников — при желании просмотрите репозиторий ниже, чтобы увидеть, что будет добавлено.',
      sourceHeading: 'Исходный код',
      viewRepository: 'Посмотреть репозиторий',
      viewPluginFiles: 'Посмотреть файлы плагина',
      enableAgent: 'Включить плагин агента после установки',
      forceReinstall: 'Принудительная переустановка (заменить, если уже установлен)',
      pinToCommit: 'Закрепить на коммите (необязательно)',
      pinToCommitPlaceholder: 'Полный SHA коммита (40 символов)',
      pinToCommitHint:
        'Все, кто установит этот SHA, получат одинаковый код; плагин перестанет обновляться до смены пина. Оставьте пустым для последнего коммита.',
      pinToCommitInvalid: 'Нужен полный SHA коммита из 40 символов (ветки и теги не принимаются).',
      install: 'Установить',
      installing: 'Установка…',
      probing: 'Осмотр репозитория…',
      probeUnavailable: 'Осмотр плагинов недоступен в этом окружении.',
      desktopUnavailable: 'Установка плагинов приложения недоступна в этом окружении.',
      selectComponent: 'Выберите хотя бы один компонент для установки.',
      agentSuccess: name => `Плагин агента ${name} установлен`,
      desktopSuccess: name => `Плагин приложения ${name} установлен`,
      agentFailed: 'Не удалось установить плагин агента',
      installUncertain:
        'Hermes перестал ждать результат установки, но плагин может всё ещё устанавливаться. Закройте это окно и обновите список плагинов перед повторной установкой.',
      desktopFailed: 'Не удалось установить плагин приложения',
      missingEnv: (name, vars) =>
        `Плагин ${name} установлен, но для работы ему нужен ключ: ${vars}. Добавьте его сейчас, иначе инструменты плагина не будут работать.`,
      toolsConnected: n => `Подключено инструментов: ${n}`,
      skillsReady: names => (names.length === 1 ? `навык ${names[0]} готов` : `готово навыков: ${names.length}`),
      nextChat: 'остальные инструменты появятся в следующем чате',
      serverNotConnected: (server, reason) => `MCP-сервер ${server} не подключён${reason ? `: ${reason}` : '.'}`,
      missingEnvAction: 'Настроить',
      alreadyInstalled: name => `${name} уже установлен.`,
      verified: 'Проверен',
      unverified: 'Не проверен',
      reviewedByNous: 'Проверен Nous.',
      installsAndEnables: profile => `Устанавливается для ${profile} и сразу включается.`,
      installsOnly: profile => `Устанавливается для ${profile}.`,
      advanced: 'Дополнительно',
      versionLabel: 'Версия',
      reviewedPin: sha => (sha ? `Проверенный пин ${sha}` : 'Проверенный пин'),
      latestCommit: 'Последний коммит',
      sourceMoved: sha =>
        sha
          ? `Репозиторий изменился после вашей проверки. Проверьте новую версию (коммит ${sha}) перед установкой.`
          : 'Репозиторий изменился после вашей проверки. Читаем новую версию…',
      legacyBackendConfirm:
        'Этот бэкенд старше приложения и не может гарантировать, что установится именно проверенная вами версия: если репозиторий с тех пор изменился, установится более новая. Обновите бэкенд, чтобы получить эту гарантию.',
      installAnyway: 'Всё равно установить',
      partialInstall: sha =>
        sha
          ? `Плагин установлен лишь частично: агентная часть установлена на коммите ${sha}, а настольная не смогла последовать за ней, потому что репозиторий изменился после вашей проверки. Включите принудительную переустановку в разделе «Дополнительно», чтобы заменить обе части показанной версией, или отмените, чтобы оставить только агентную часть.`
          : 'Плагин установлен лишь частично: агентная часть установлена, а настольная не смогла последовать за ней, потому что репозиторий изменился после вашей проверки. Включите принудительную переустановку в разделе «Дополнительно», чтобы заменить обе части показанной версией, или отмените, чтобы оставить только агентную часть.',
      nothingToInstall: 'В этом пакете нечего устанавливать здесь.'
    }
  }
} satisfies Pick<SettingsOverrides, 'pluginPages' | 'plugins'>

/** Russian copy for the Capabilities ▸ Plugins tab: the page blurb and a plugin's folder access. */
export const ruPluginsTab = {
  capabilitiesTitle: 'Возможности хоста',
  pinInspectionFailed: (pin, reason) => `Не удалось проверить коммит ${pin}: ${reason}`,
  pinInspectionMismatch: pin => `Коммит ${pin} не проверен. Повторите проверку перед установкой.`,
  pageBlurb:
    'Плагин может расширять приложение, агента или оба сразу — у каждой части свой переключатель.',
  restartRequired: 'Нужен перезапуск',
  restartRequiredTip: 'Перезапустите Hermes, чтобы этот плагин начал действовать.',
  restartRequiredToast: (name: string) => `Плагин ${name} включён. Перезапустите Hermes, чтобы он начал действовать.`,
  restartRequiredBanner: (count: number, names: string) =>
    count === 1
      ? `Чтобы плагин ${names} начал действовать, перезапустите Hermes.`
      : `Чтобы плагины (${count}) начали действовать, перезапустите Hermes: ${names}.`,
  folderAccess: {
    title: 'Доступ к папкам',
    hint: (name: string) => `${name} может читать и изменять файлы в этих папках. Отзыв доступа действует сразу.`,
    revoke: 'Отозвать',
    revokeLabel: (path: string) => `Отозвать доступ к ${path}`,
    revoked: (name: string, path: string) => `${name} больше не может использовать ${path}.`,
    revokeFailed: (name: string) => `Не удалось отозвать доступ ${name} к папкам`,
    pickerTitle: (name: string) => `Выберите папку для ${name}`,
    pickerButton: 'Разрешить доступ',
    refusedProtected: (name: string) =>
      `${name} не может использовать эту папку: в ней хранятся настройки, ключи или данные плагинов Hermes. Выберите папку, в которой их нет.`,
    loadFailed: (name: string) => `Не удалось загрузить папки, открытые для ${name}.`
  },
  leftoverAccess: {
    title: 'Сохранённый доступ остался',
    message: (name: string, ids: string) =>
      `Плагин ${name} удалён, но доступ к папкам или страницам всё ещё сохранён для: ${ids}. Ни один известный установленный плагин его не использует.`,
    uncertain: 'Он может принадлежать другому плагину.',
    clear: 'Удалить доступ',
    cleared: 'Сохранённый доступ удалён.',
    clearFailed: 'Не удалось удалить сохранённый доступ'
  }
} satisfies NonNullable<NonNullable<TranslationOverrides['skills']>['plugins']>
