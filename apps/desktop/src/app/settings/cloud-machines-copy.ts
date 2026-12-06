import { type BundledLocale, isBundledLocale, useI18n } from '@/i18n'

/** Copy for the Hermes Cloud machines surfaces (the Machines page's Hermes Cloud section, the add
 *  editor's Cloud tab, auto-saved rows). "Machine" is the Hermes Cloud product's
 *  own noun in both shells, so this lives beside the page copy rather than in the base catalog,
 *  where classic keeps "gateway" for a Hermes backend. */
export interface CloudMachinesCopy {
  title: string
  desc: string
  editorSignedIn: string
  accountProvider: string
  accountMenu: (team: string) => string
  refresh: string
  refreshFailed: string
  providerSignOutHint: string
  loading: string
  loadFailed: string
  noGateway: string
  retry: string
  noMachines: string
  listStale: (error: string) => string
  status: { running: string; sleeping: string; starting: string; stopped: string; error: string }
  health: { degraded: string; unhealthy: string }
  saved: string
  missing: string
  start: string
  startFailed: string
  /** The install login predates the Cloud scope (`errorCode: cloud_scope_required`). */
  signInAgain: string
  scopeRequiredHint: string
  rowTeam: (team: string) => string
  removeAutoDesc: (label: string, team: string) => string
  /** The unified Hermes Cloud view under the Connection mode cards. */
  page: {
    savedTitle: string
    savedDesc: string
    useMachine: string
    active: string
    thisDevice: string
    thisDeviceDesc: string
    signInDesc: string
  }
  /** A refused Start, by the portal's code. */
  errors: {
    internal_error: string
    temporarily_unavailable: string
    unknown: string
  }
}

const en: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Machines your Nous account runs on Hermes Cloud. Each one is saved here, with its agents, as soon as it is ready.',
  editorSignedIn: 'Your Hermes Cloud machines are saved automatically and listed under Hermes Cloud on this page.',
  accountProvider: "This Hermes's own Nous sign-in",
  accountMenu: team => `Account options: ${team}`,
  refresh: 'Refresh',
  refreshFailed: 'Couldn’t refresh Hermes Cloud machines',
  providerSignOutHint: 'This is the account Hermes uses for models. Sign it out from Model settings.',
  loading: 'Loading Hermes Cloud machines',
  loadFailed: 'Couldn’t read your Hermes Cloud accounts.',
  noGateway: 'Hermes Cloud needs a running Hermes: neither this computer’s nor the active connection’s answered.',
  retry: 'Try again',
  noMachines: 'No machines in this team yet.',
  listStale: error => `Couldn’t refresh (${error}). Showing the last list.`,
  status: { running: 'Running', sleeping: 'Sleeping', starting: 'Starting', stopped: 'Stopped', error: 'Error' },
  health: { degraded: 'Degraded', unhealthy: 'Unhealthy' },
  saved: 'Saved',
  missing: 'No longer in this team',
  start: 'Start',
  startFailed: 'Couldn’t start the machine',
  signInAgain: 'Sign in again',
  scopeRequiredHint:
    'This sign-in predates Hermes Cloud access. Sign in to Nous again (Providers settings, or `hermes auth login nous`) to open machines from this account.',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}” is removed from this app, but Hermes adds it back the next time it lists ${team}’s machines.`,
  page: {
    savedTitle: 'Saved Cloud machines',
    savedDesc: 'Machines you saved by hand. Use one without changing your default.',
    useMachine: 'Use machine',
    active: 'Active in this window',
    thisDevice: 'This device',
    thisDeviceDesc: 'The machine you are using right now. It is not saved as a connection.',
    signInDesc:
      'Sign Hermes in to Nous (Providers settings, or `hermes auth login nous`) and every machine on that account appears here.'
  },
  errors: {
    internal_error: 'Hermes Cloud hit an error. Try again.',
    temporarily_unavailable: 'Hermes Cloud is temporarily unavailable. Try again in a moment.',
    unknown: 'Something went wrong. Try again.'
  }
}

const de: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Maschinen, die dein Nous-Konto in Hermes Cloud betreibt. Jede wird hier mit ihren Agenten gespeichert, sobald sie bereit ist.',
  editorSignedIn:
    'Deine Hermes-Cloud-Maschinen werden automatisch gespeichert und auf dieser Seite unter Hermes Cloud aufgeführt.',
  accountProvider: 'Die eigene Nous-Anmeldung dieses Hermes',
  accountMenu: team => `Kontooptionen: ${team}`,
  refresh: 'Aktualisieren',
  refreshFailed: 'Hermes-Cloud-Maschinen konnten nicht aktualisiert werden',
  providerSignOutHint: 'Dieses Konto nutzt Hermes für Modelle. Melde es in den Modelleinstellungen ab.',
  loading: 'Hermes-Cloud-Maschinen werden geladen',
  loadFailed: 'Deine Hermes-Cloud-Konten konnten nicht gelesen werden.',
  noGateway:
    'Hermes Cloud braucht ein laufendes Hermes: Weder das dieses Computers noch das der aktiven Verbindung hat geantwortet.',
  retry: 'Erneut versuchen',
  noMachines: 'Noch keine Maschinen in diesem Team.',
  listStale: error => `Aktualisierung fehlgeschlagen (${error}). Die letzte Liste wird angezeigt.`,
  status: { running: 'Läuft', sleeping: 'Ruht', starting: 'Startet', stopped: 'Gestoppt', error: 'Fehler' },
  health: { degraded: 'Eingeschränkt', unhealthy: 'Gestört' },
  saved: 'Gespeichert',
  missing: 'Nicht mehr in diesem Team',
  start: 'Starten',
  startFailed: 'Die Maschine konnte nicht gestartet werden',
  signInAgain: 'Erneut anmelden',
  scopeRequiredHint:
    'Diese Anmeldung ist älter als der Hermes-Cloud-Zugriff. Melde dich erneut bei Nous an (Anbieter-Einstellungen oder `hermes auth login nous`), um Maschinen mit diesem Konto zu öffnen.',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `„${label}“ wird aus dieser App entfernt, aber Hermes fügt es wieder hinzu, wenn es das nächste Mal die Maschinen von ${team} abruft.`,
  page: {
    savedTitle: 'Gespeicherte Cloud-Maschinen',
    savedDesc: 'Maschinen, die du selbst gespeichert hast. Nutze eine, ohne deinen Standard zu ändern.',
    useMachine: 'Maschine nutzen',
    active: 'In diesem Fenster aktiv',
    thisDevice: 'Dieses Gerät',
    thisDeviceDesc: 'Die Maschine, die du gerade nutzt. Sie wird nicht als Verbindung gespeichert.',
    signInDesc:
      'Melde Hermes bei Nous an (Anbieter-Einstellungen oder `hermes auth login nous`), dann erscheint hier jede Maschine dieses Kontos.'
  },
  errors: {
    internal_error: 'In Hermes Cloud ist ein Fehler aufgetreten. Versuche es erneut.',
    temporarily_unavailable: 'Hermes Cloud ist vorübergehend nicht erreichbar. Versuche es gleich noch einmal.',
    unknown: 'Etwas ist schiefgelaufen. Versuche es erneut.'
  }
}

const es: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Las máquinas que tu cuenta de Nous ejecuta en Hermes Cloud. Cada una se guarda aquí, con sus agentes, en cuanto está lista.',
  editorSignedIn: 'Tus máquinas de Hermes Cloud se guardan automáticamente y aparecen en Hermes Cloud en esta página.',
  accountProvider: 'El inicio de sesión de Nous de este Hermes',
  accountMenu: team => `Opciones de la cuenta: ${team}`,
  refresh: 'Actualizar',
  refreshFailed: 'No se pudieron actualizar las máquinas de Hermes Cloud',
  providerSignOutHint: 'Hermes usa esta cuenta para los modelos. Cierra su sesión desde los ajustes de Modelo.',
  loading: 'Cargando máquinas de Hermes Cloud',
  loadFailed: 'No se pudieron leer tus cuentas de Hermes Cloud.',
  noGateway:
    'Hermes Cloud necesita un Hermes en marcha: no respondió ni el de este equipo ni el de la conexión activa.',
  retry: 'Reintentar',
  noMachines: 'Todavía no hay máquinas en este equipo.',
  listStale: error => `No se pudo actualizar (${error}). Se muestra la última lista.`,
  status: { running: 'En marcha', sleeping: 'En reposo', starting: 'Iniciando', stopped: 'Detenida', error: 'Error' },
  health: { degraded: 'Degradada', unhealthy: 'Con fallos' },
  saved: 'Guardada',
  missing: 'Ya no está en este equipo',
  start: 'Iniciar',
  startFailed: 'No se pudo iniciar la máquina',
  signInAgain: 'Volver a iniciar sesión',
  scopeRequiredHint:
    'Este inicio de sesión es anterior al acceso a Hermes Cloud. Vuelve a iniciar sesión en Nous (ajustes de Proveedores o `hermes auth login nous`) para abrir máquinas con esta cuenta.',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}” se quita de esta app, pero Hermes la vuelve a añadir la próxima vez que liste las máquinas de ${team}.`,
  page: {
    savedTitle: 'Máquinas Cloud guardadas',
    savedDesc: 'Máquinas que guardaste a mano. Usa una sin cambiar la predeterminada.',
    useMachine: 'Usar máquina',
    active: 'Activa en esta ventana',
    thisDevice: 'Este dispositivo',
    thisDeviceDesc: 'La máquina que estás usando ahora. No se guarda como conexión.',
    signInDesc:
      'Inicia sesión de Hermes en Nous (ajustes de Proveedores o `hermes auth login nous`) y aquí aparecerán todas las máquinas de esa cuenta.'
  },
  errors: {
    internal_error: 'Hermes Cloud tuvo un error. Inténtalo de nuevo.',
    temporarily_unavailable: 'Hermes Cloud no está disponible temporalmente. Inténtalo en un momento.',
    unknown: 'Algo salió mal. Inténtalo de nuevo.'
  }
}

const fr: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Les machines que votre compte Nous fait tourner sur Hermes Cloud. Chacune est enregistrée ici, avec ses agents, dès qu’elle est prête.',
  editorSignedIn:
    'Vos machines Hermes Cloud sont enregistrées automatiquement et listées sous Hermes Cloud sur cette page.',
  accountProvider: 'La connexion Nous propre à ce Hermes',
  accountMenu: team => `Options du compte : ${team}`,
  refresh: 'Actualiser',
  refreshFailed: 'Impossible d’actualiser les machines Hermes Cloud',
  providerSignOutHint: 'Hermes utilise ce compte pour les modèles. Déconnectez-le depuis les réglages du modèle.',
  loading: 'Chargement des machines Hermes Cloud',
  loadFailed: 'Impossible de lire vos comptes Hermes Cloud.',
  noGateway:
    'Hermes Cloud a besoin d’un Hermes actif : ni celui de cet ordinateur ni celui de la connexion active n’a répondu.',
  retry: 'Réessayer',
  noMachines: 'Aucune machine dans cette équipe pour l’instant.',
  listStale: error => `Actualisation impossible (${error}). La dernière liste est affichée.`,
  status: { running: 'En marche', sleeping: 'En veille', starting: 'Démarrage', stopped: 'Arrêtée', error: 'Erreur' },
  health: { degraded: 'Dégradée', unhealthy: 'Défaillante' },
  saved: 'Enregistrée',
  missing: 'Ne fait plus partie de cette équipe',
  start: 'Démarrer',
  startFailed: 'Impossible de démarrer la machine',
  signInAgain: 'Se reconnecter',
  scopeRequiredHint:
    'Cette connexion est antérieure à l’accès Hermes Cloud. Reconnectez-vous à Nous (réglages Fournisseurs, ou `hermes auth login nous`) pour ouvrir des machines avec ce compte.',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `« ${label} » est retirée de cette app, mais Hermes la rajoute la prochaine fois qu’il liste les machines de ${team}.`,
  page: {
    savedTitle: 'Machines Cloud enregistrées',
    savedDesc:
      'Les machines que vous avez enregistrées vous-même. Utilisez-en une sans changer votre choix par défaut.',
    useMachine: 'Utiliser la machine',
    active: 'Active dans cette fenêtre',
    thisDevice: 'Cet appareil',
    thisDeviceDesc: 'La machine que vous utilisez en ce moment. Elle n’est pas enregistrée comme connexion.',
    signInDesc:
      'Connectez Hermes à Nous (réglages Fournisseurs, ou `hermes auth login nous`) : chaque machine de ce compte apparaît ici.'
  },
  errors: {
    internal_error: 'Hermes Cloud a rencontré une erreur. Réessayez.',
    temporarily_unavailable: 'Hermes Cloud est momentanément indisponible. Réessayez dans un instant.',
    unknown: 'Un problème est survenu. Réessayez.'
  }
}

const ja: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Nous アカウントが Hermes Cloud で動かしているマシンです。準備ができたマシンはエージェントごとここに自動で保存されます。',
  editorSignedIn: 'Hermes Cloud のマシンは自動で保存され、このページの Hermes Cloud に表示されます。',
  accountProvider: 'この Hermes 自身の Nous サインイン',
  accountMenu: team => `アカウントのオプション: ${team}`,
  refresh: '更新',
  refreshFailed: 'Hermes Cloud のマシンを更新できませんでした',
  providerSignOutHint: 'Hermes はこのアカウントをモデルに使っています。サインアウトはモデル設定から行ってください。',
  loading: 'Hermes Cloud のマシンを読み込み中',
  loadFailed: 'Hermes Cloud のアカウントを読み込めませんでした。',
  noGateway:
    'Hermes Cloud には実行中の Hermes が必要です。このコンピューターのものも、アクティブな接続のものも応答しませんでした。',
  retry: '再試行',
  noMachines: 'このチームにはまだマシンがありません。',
  listStale: error => `更新できませんでした（${error}）。前回の一覧を表示しています。`,
  status: { running: '実行中', sleeping: 'スリープ中', starting: '起動中', stopped: '停止', error: 'エラー' },
  health: { degraded: '低下', unhealthy: '異常' },
  saved: '保存済み',
  missing: 'このチームにはもうありません',
  start: '起動',
  startFailed: 'マシンを起動できませんでした',
  signInAgain: 'もう一度サインイン',
  scopeRequiredHint:
    'このサインインは Hermes Cloud へのアクセスより前のものです。このアカウントでマシンを開くには、Nous にもう一度サインインしてください（プロバイダー設定、または `hermes auth login nous`）。',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `「${label}」はこのアプリから削除されますが、次に ${team} のマシンを一覧するときに Hermes が再び追加します。`,
  page: {
    savedTitle: '保存済みの Cloud マシン',
    savedDesc: '手動で保存したマシンです。既定を変えずに使えます。',
    useMachine: 'マシンを使う',
    active: 'このウィンドウで使用中',
    thisDevice: 'このデバイス',
    thisDeviceDesc: 'いま使っているマシンです。接続としては保存されません。',
    signInDesc:
      'Hermes を Nous にサインインすると（プロバイダー設定、または `hermes auth login nous`）、そのアカウントのすべてのマシンがここに表示されます。'
  },
  errors: {
    internal_error: 'Hermes Cloud でエラーが発生しました。もう一度お試しください。',
    temporarily_unavailable: 'Hermes Cloud は一時的に利用できません。少し待ってからお試しください。',
    unknown: '問題が発生しました。もう一度お試しください。'
  }
}

const zh: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: '你的 Nous 账户在 Hermes Cloud 上运行的机器。每台机器准备就绪后，会连同其智能体自动保存在这里。',
  editorSignedIn: '你的 Hermes Cloud 机器会自动保存，并列在本页的 Hermes Cloud 下。',
  accountProvider: '此 Hermes 自己的 Nous 登录',
  accountMenu: team => `账户选项：${team}`,
  refresh: '刷新',
  refreshFailed: '无法刷新 Hermes Cloud 机器',
  providerSignOutHint: 'Hermes 用这个账户调用模型。请在模型设置中退出登录。',
  loading: '正在加载 Hermes Cloud 机器',
  loadFailed: '无法读取你的 Hermes Cloud 账户。',
  noGateway: 'Hermes Cloud 需要正在运行的 Hermes：这台电脑上的和当前连接的都没有响应。',
  retry: '重试',
  noMachines: '这个团队还没有机器。',
  listStale: error => `无法刷新（${error}）。正在显示上次的列表。`,
  status: { running: '运行中', sleeping: '休眠中', starting: '启动中', stopped: '已停止', error: '错误' },
  health: { degraded: '性能下降', unhealthy: '异常' },
  saved: '已保存',
  missing: '已不在此团队中',
  start: '启动',
  startFailed: '无法启动机器',
  signInAgain: '重新登录',
  scopeRequiredHint:
    '此登录早于 Hermes Cloud 访问权限。请重新登录 Nous（在提供商设置中，或运行 `hermes auth login nous`），以便用此账户打开机器。',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) => `“${label}”会从此应用中移除，但 Hermes 下次列出 ${team} 的机器时会再次添加它。`,
  page: {
    savedTitle: '已保存的 Cloud 机器',
    savedDesc: '你手动保存的机器。使用其中一台不会更改默认设置。',
    useMachine: '使用机器',
    active: '在此窗口中使用',
    thisDevice: '此设备',
    thisDeviceDesc: '你当前正在使用的机器。它不会保存为连接。',
    signInDesc:
      '让 Hermes 登录 Nous（在提供商设置中，或运行 `hermes auth login nous`），该账户的所有机器都会显示在这里。'
  },
  errors: {
    internal_error: 'Hermes Cloud 出错了。请重试。',
    temporarily_unavailable: 'Hermes Cloud 暂时不可用。请稍后再试。',
    unknown: '出了点问题。请重试。'
  }
}

const zhHant: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: '你的 Nous 帳戶在 Hermes Cloud 上執行的機器。每台機器準備就緒後，會連同其代理自動儲存在這裡。',
  editorSignedIn: '你的 Hermes Cloud 機器會自動儲存，並列在本頁的 Hermes Cloud 下。',
  accountProvider: '此 Hermes 自己的 Nous 登入',
  accountMenu: team => `帳戶選項：${team}`,
  refresh: '重新整理',
  refreshFailed: '無法重新整理 Hermes Cloud 機器',
  providerSignOutHint: 'Hermes 使用這個帳戶呼叫模型。請在模型設定中登出。',
  loading: '正在載入 Hermes Cloud 機器',
  loadFailed: '無法讀取你的 Hermes Cloud 帳戶。',
  noGateway: 'Hermes Cloud 需要正在執行的 Hermes：這台電腦上的和目前連線的都沒有回應。',
  retry: '重試',
  noMachines: '這個團隊還沒有機器。',
  listStale: error => `無法重新整理（${error}）。正在顯示上次的清單。`,
  status: { running: '執行中', sleeping: '休眠中', starting: '啟動中', stopped: '已停止', error: '錯誤' },
  health: { degraded: '效能下降', unhealthy: '異常' },
  saved: '已儲存',
  missing: '已不在此團隊中',
  start: '啟動',
  startFailed: '無法啟動機器',
  signInAgain: '重新登入',
  scopeRequiredHint:
    '此登入早於 Hermes Cloud 存取權限。請重新登入 Nous（在提供者設定中，或執行 `hermes auth login nous`），以便用此帳戶開啟機器。',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) => `「${label}」會從此應用程式中移除，但 Hermes 下次列出 ${team} 的機器時會再次加入。`,
  page: {
    savedTitle: '已儲存的 Cloud 機器',
    savedDesc: '你手動儲存的機器。使用其中一台不會變更預設設定。',
    useMachine: '使用機器',
    active: '在此視窗中使用',
    thisDevice: '此裝置',
    thisDeviceDesc: '你目前正在使用的機器。它不會儲存為連線。',
    signInDesc:
      '讓 Hermes 登入 Nous（在提供者設定中，或執行 `hermes auth login nous`），該帳戶的所有機器都會顯示在這裡。'
  },
  errors: {
    internal_error: 'Hermes Cloud 發生錯誤。請重試。',
    temporarily_unavailable: 'Hermes Cloud 暫時無法使用。請稍後再試。',
    unknown: '發生了問題。請重試。'
  }
}

const ru: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Машины, которые ваш аккаунт Nous запускает в Hermes Cloud. Каждая сохраняется здесь вместе со своими агентами, как только будет готова.',
  editorSignedIn:
    'Ваши машины Hermes Cloud сохраняются автоматически и показаны в разделе Hermes Cloud на этой странице.',
  accountProvider: 'Собственный вход Nous этого Hermes',
  accountMenu: team => `Параметры аккаунта: ${team}`,
  refresh: 'Обновить',
  refreshFailed: 'Не удалось обновить машины Hermes Cloud',
  providerSignOutHint: 'Hermes использует этот аккаунт для моделей. Выйти из него можно в настройках модели.',
  loading: 'Загрузка машин Hermes Cloud',
  loadFailed: 'Не удалось прочитать ваши аккаунты Hermes Cloud.',
  noGateway: 'Для Hermes Cloud нужен запущенный Hermes: не ответил ни этот компьютер, ни активное подключение.',
  retry: 'Повторить',
  noMachines: 'В этой команде пока нет машин.',
  listStale: error => `Не удалось обновить (${error}). Показан последний список.`,
  status: { running: 'Работает', sleeping: 'Спит', starting: 'Запускается', stopped: 'Остановлена', error: 'Ошибка' },
  health: { degraded: 'Сбои', unhealthy: 'Неисправна' },
  saved: 'Сохранена',
  missing: 'Больше не в этой команде',
  start: 'Запустить',
  startFailed: 'Не удалось запустить машину',
  signInAgain: 'Войти снова',
  scopeRequiredHint:
    'Этот вход сделан до появления доступа к Hermes Cloud. Войдите в Nous снова (настройки провайдеров или `hermes auth login nous`), чтобы открывать машины с этого аккаунта.',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `«${label}» будет удалена из приложения, но Hermes снова добавит её, когда в следующий раз получит список машин ${team}.`,
  page: {
    savedTitle: 'Сохранённые машины Cloud',
    savedDesc: 'Машины, которые вы сохранили вручную. Используйте любую, не меняя основную.',
    useMachine: 'Использовать машину',
    active: 'Активна в этом окне',
    thisDevice: 'Это устройство',
    thisDeviceDesc: 'Машина, которой вы пользуетесь сейчас. Она не сохраняется как подключение.',
    signInDesc:
      'Войдите в Nous в Hermes (настройки провайдеров или `hermes auth login nous`), и здесь появятся все машины этого аккаунта.'
  },
  errors: {
    internal_error: 'В Hermes Cloud произошла ошибка. Попробуйте снова.',
    temporarily_unavailable: 'Hermes Cloud временно недоступен. Попробуйте через минуту.',
    unknown: 'Что-то пошло не так. Попробуйте снова.'
  }
}

const ar: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'الأجهزة التي يشغّلها حساب Nous الخاص بك على Hermes Cloud. يُحفظ كل جهاز هنا مع وكلائه بمجرد أن يصبح جاهزًا.',
  editorSignedIn: 'تُحفظ أجهزة Hermes Cloud تلقائيًا وتظهر تحت Hermes Cloud في هذه الصفحة.',
  accountProvider: 'تسجيل دخول Nous الخاص بـ Hermes هذا',
  accountMenu: team => `خيارات الحساب: ${team}`,
  refresh: 'تحديث',
  refreshFailed: 'تعذّر تحديث أجهزة Hermes Cloud',
  providerSignOutHint: 'يستخدم Hermes هذا الحساب للنماذج. سجّل الخروج منه من إعدادات النموذج.',
  loading: 'جارٍ تحميل أجهزة Hermes Cloud',
  loadFailed: 'تعذّرت قراءة حسابات Hermes Cloud الخاصة بك.',
  noGateway: 'يحتاج Hermes Cloud إلى Hermes قيد التشغيل: لم يستجب Hermes هذا الكمبيوتر ولا Hermes الاتصال النشط.',
  retry: 'إعادة المحاولة',
  noMachines: 'لا توجد أجهزة في هذا الفريق بعد.',
  listStale: error => `تعذّر التحديث (${error}). تُعرض آخر قائمة.`,
  status: { running: 'قيد التشغيل', sleeping: 'في وضع السكون', starting: 'قيد البدء', stopped: 'متوقف', error: 'خطأ' },
  health: { degraded: 'أداء منخفض', unhealthy: 'غير سليم' },
  saved: 'محفوظ',
  missing: 'لم يعد في هذا الفريق',
  start: 'تشغيل',
  startFailed: 'تعذّر تشغيل الجهاز',
  signInAgain: 'تسجيل الدخول مجددًا',
  scopeRequiredHint:
    'تسجيل الدخول هذا أقدم من صلاحية الوصول إلى Hermes Cloud. سجّل الدخول إلى Nous مجددًا (من إعدادات المزوّدين، أو `hermes auth login nous`) لفتح الأجهزة من هذا الحساب.',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `سيُزال «${label}» من هذا التطبيق، لكن Hermes يعيد إضافته في المرة التالية التي يسرد فيها أجهزة ${team}.`,
  page: {
    savedTitle: 'أجهزة Cloud المحفوظة',
    savedDesc: 'الأجهزة التي حفظتها بنفسك. استخدم أيًّا منها دون تغيير الافتراضي.',
    useMachine: 'استخدام الجهاز',
    active: 'نشط في هذه النافذة',
    thisDevice: 'هذا الجهاز',
    thisDeviceDesc: 'الجهاز الذي تستخدمه الآن. لا يُحفظ كاتصال.',
    signInDesc:
      'سجّل دخول Hermes إلى Nous (من إعدادات المزوّدين، أو `hermes auth login nous`) وستظهر هنا كل أجهزة ذلك الحساب.'
  },
  errors: {
    internal_error: 'حدث خطأ في Hermes Cloud. حاول مجددًا.',
    temporarily_unavailable: 'Hermes Cloud غير متاح مؤقتًا. حاول بعد قليل.',
    unknown: 'حدث خطأ ما. حاول مجددًا.'
  }
}

const COPY: Record<BundledLocale, CloudMachinesCopy> = { en, de, es, fr, ja, zh, 'zh-hant': zhHant, ru, ar }

export function cloudMachinesCopy(locale: string): CloudMachinesCopy {
  return COPY[isBundledLocale(locale) ? locale : 'en']
}

export function useCloudMachinesCopy(): CloudMachinesCopy {
  return cloudMachinesCopy(useI18n().locale)
}
