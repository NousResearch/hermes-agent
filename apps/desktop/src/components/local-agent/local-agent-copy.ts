import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

import type { LocalAgentError } from '../../../electron/local-agent/types'

export interface LocalAgentCopy {
  available: string
  about: (size: string, installed: string) => string
  install: string
  existingTitle: string
  existing: string
  useExisting: string
  downloadingTitle: string
  keepChatting: string
  resumes: string
  progress: (received: string, total: string) => string
  installingTitle: string
  readyTitle: string
  ready: string
  readyWelcome: string
  recoveryTitle: string
  recovery: string
  fallback: string
  open: string
  autostart: string
  removeTitle: string
  remove: string
  keep: string
  disconnect: string
  disconnectTitle: string
  disconnectBody: string
  damagedTitle: string
  damaged: string
  repair: string
  removingTitle: string
  errors: Record<LocalAgentError, string>
}

const copy: Record<BundledLocale, LocalAgentCopy> = {
  en: {
    available: 'Adds a separate agent that works here, even when the app is closed.',
    about: (size, installed) => `${size} download, about ${installed} on disk.`,
    install: 'Install',
    existingTitle: 'Hermes is already on this computer',
    existing: 'Use the copy you already have. It keeps its own updates.',
    useExisting: 'Use existing install',
    downloadingTitle: 'Downloading Hermes',
    keepChatting: 'You can keep chatting.',
    resumes: 'If the connection drops, it picks up where it stopped.',
    progress: (received, total) => `${received} of ${total}`,
    installingTitle: 'Installing Hermes',
    readyTitle: 'This computer is ready',
    ready: 'It’s now one of your machines. Your remote chats stay where they are.',
    readyWelcome: 'Hermes is installed and ready to use here.',
    recoveryTitle: 'Hermes on this computer',
    recovery: 'If Hermes won’t start here, you can take it out of this app.',
    fallback: 'You can use Hermes on this computer instead.',
    open: 'Open',
    autostart: 'Start at login',
    removeTitle: 'Remove Hermes from this computer?',
    remove: 'Routines and bots here will stop. Your chats, memory and settings are kept for next time.',
    keep: 'Keep',
    disconnect: 'Disconnect',
    disconnectTitle: 'Disconnect Hermes on this computer?',
    disconnectBody: 'Hermes stays installed on this computer. It just won’t appear in this app.',
    damagedTitle: 'Hermes on this computer needs repair',
    damaged: 'Some of its files are missing or damaged.',
    repair: 'Repair',
    removingTitle: 'Removing Hermes…',
    errors: {
      busy: 'Hermes is still working on this computer. Try again when it’s done.',
      'in-use': 'Another program is using Hermes on this computer. Close it and try again.',
      network: 'The download stopped. Check your connection and try again.',
      space: 'There isn’t enough disk space.',
      verify: 'The download was damaged. Try again.',
      incompatible: 'Your saved Hermes data needs a newer version.',
      failed: 'Something went wrong. Try again.'
    }
  },
  de: {
    available: 'Fügt einen eigenen Agenten hinzu, der hier arbeitet, auch wenn die App geschlossen ist.',
    about: (size, installed) => `${size} Download, etwa ${installed} auf dem Datenträger.`,
    install: 'Installieren',
    existingTitle: 'Hermes ist bereits auf diesem Computer',
    existing: 'Nutze deine vorhandene Installation. Sie aktualisiert sich weiterhin selbst.',
    useExisting: 'Vorhandene Installation nutzen',
    downloadingTitle: 'Hermes wird heruntergeladen',
    keepChatting: 'Du kannst weiterchatten.',
    resumes: 'Bricht die Verbindung ab, geht es dort weiter, wo der Download aufgehört hat.',
    progress: (received, total) => `${received} von ${total}`,
    installingTitle: 'Hermes wird installiert',
    readyTitle: 'Dieser Computer ist bereit',
    ready: 'Er gehört jetzt zu deinen Rechnern. Deine entfernten Chats bleiben, wo sie sind.',
    readyWelcome: 'Hermes ist installiert und kann hier verwendet werden.',
    recoveryTitle: 'Hermes auf diesem Computer',
    recovery: 'Wenn Hermes hier nicht startet, kannst du es aus dieser App nehmen.',
    fallback: 'Du kannst stattdessen Hermes auf diesem Computer verwenden.',
    open: 'Öffnen',
    autostart: 'Bei der Anmeldung starten',
    removeTitle: 'Hermes von diesem Computer entfernen?',
    remove:
      'Routinen und Bots hier werden beendet. Deine Chats, Erinnerungen und Einstellungen bleiben für das nächste Mal erhalten.',
    keep: 'Behalten',
    disconnect: 'Trennen',
    disconnectTitle: 'Hermes auf diesem Computer trennen?',
    disconnectBody: 'Hermes bleibt auf diesem Computer installiert und erscheint nur nicht mehr in dieser App.',
    damagedTitle: 'Hermes auf diesem Computer muss repariert werden',
    damaged: 'Einige Dateien fehlen oder sind beschädigt.',
    repair: 'Reparieren',
    removingTitle: 'Hermes wird entfernt…',
    errors: {
      busy: 'Hermes arbeitet noch auf diesem Computer. Versuche es erneut, wenn die Arbeit fertig ist.',
      'in-use': 'Ein anderes Programm verwendet Hermes auf diesem Computer. Schließe es und versuche es erneut.',
      network: 'Der Download wurde unterbrochen. Prüfe deine Verbindung und versuche es erneut.',
      space: 'Es ist nicht genug Speicherplatz frei.',
      verify: 'Der Download war beschädigt. Versuche es erneut.',
      incompatible: 'Deine gespeicherten Hermes-Daten benötigen eine neuere Version.',
      failed: 'Etwas ist schiefgelaufen. Versuche es erneut.'
    }
  },
  es: {
    available: 'Añade un agente independiente que trabaja aquí, incluso con la aplicación cerrada.',
    about: (size, installed) => `Descarga de ${size}, unos ${installed} en disco.`,
    install: 'Instalar',
    existingTitle: 'Hermes ya está en este equipo',
    existing: 'Usa la copia que ya tienes. Conserva sus propias actualizaciones.',
    useExisting: 'Usar la instalación existente',
    downloadingTitle: 'Descargando Hermes',
    keepChatting: 'Puedes seguir chateando.',
    resumes: 'Si se corta la conexión, continuará donde se detuvo.',
    progress: (received, total) => `${received} de ${total}`,
    installingTitle: 'Instalando Hermes',
    readyTitle: 'Este equipo está listo',
    ready: 'Ahora es una de tus máquinas. Tus chats remotos siguen donde están.',
    readyWelcome: 'Hermes está instalado y listo para usarse aquí.',
    recoveryTitle: 'Hermes en este equipo',
    recovery: 'Si Hermes no se inicia aquí, puedes quitarlo de esta aplicación.',
    fallback: 'Puedes usar Hermes en este equipo en su lugar.',
    open: 'Abrir',
    autostart: 'Ejecutar al iniciar sesión',
    removeTitle: '¿Quitar Hermes de este equipo?',
    remove:
      'Las rutinas y los bots de este equipo se detendrán. Tus chats, tu memoria y tus ajustes se conservan para la próxima vez.',
    keep: 'Conservar',
    disconnect: 'Desconectar',
    disconnectTitle: '¿Desconectar Hermes en este equipo?',
    disconnectBody: 'Hermes seguirá instalado en este equipo. Solo dejará de aparecer en esta aplicación.',
    damagedTitle: 'Hay que reparar Hermes en este equipo',
    damaged: 'Faltan algunos de sus archivos o están dañados.',
    repair: 'Reparar',
    removingTitle: 'Quitando Hermes…',
    errors: {
      busy: 'Hermes sigue trabajando en este equipo. Inténtalo de nuevo cuando termine.',
      'in-use': 'Otro programa está usando Hermes en este equipo. Ciérralo e inténtalo de nuevo.',
      network: 'La descarga se detuvo. Comprueba tu conexión e inténtalo de nuevo.',
      space: 'No hay suficiente espacio en disco.',
      verify: 'La descarga estaba dañada. Inténtalo de nuevo.',
      incompatible: 'Tus datos guardados de Hermes necesitan una versión más reciente.',
      failed: 'Algo salió mal. Inténtalo de nuevo.'
    }
  },
  fr: {
    available: 'Ajoute un agent distinct qui travaille ici, même lorsque l’application est fermée.',
    about: (size, installed) => `${size} à télécharger, environ ${installed} sur le disque.`,
    install: 'Installer',
    existingTitle: 'Hermes est déjà sur cet ordinateur',
    existing: 'Utilisez la copie que vous avez déjà. Elle conserve ses propres mises à jour.',
    useExisting: 'Utiliser l’installation existante',
    downloadingTitle: 'Téléchargement de Hermes',
    keepChatting: 'Vous pouvez continuer à discuter.',
    resumes: 'Si la connexion est coupée, le téléchargement reprend là où il s’est arrêté.',
    progress: (received, total) => `${received} sur ${total}`,
    installingTitle: 'Installation de Hermes',
    readyTitle: 'Cet ordinateur est prêt',
    ready: 'Il fait maintenant partie de vos machines. Vos discussions à distance restent où elles sont.',
    readyWelcome: 'Hermes est installé et prêt à être utilisé ici.',
    recoveryTitle: 'Hermes sur cet ordinateur',
    recovery: 'Si Hermes ne démarre pas ici, vous pouvez le retirer de cette application.',
    fallback: 'Vous pouvez utiliser Hermes sur cet ordinateur à la place.',
    open: 'Ouvrir',
    autostart: 'Démarrer à l’ouverture de session',
    removeTitle: 'Supprimer Hermes de cet ordinateur ?',
    remove:
      'Les routines et les bots de cet ordinateur s’arrêteront. Vos discussions, votre mémoire et vos réglages sont conservés pour la prochaine fois.',
    keep: 'Conserver',
    disconnect: 'Déconnecter',
    disconnectTitle: 'Déconnecter Hermes sur cet ordinateur ?',
    disconnectBody: 'Hermes reste installé sur cet ordinateur. Il n’apparaîtra simplement plus dans cette application.',
    damagedTitle: 'Hermes doit être réparé sur cet ordinateur',
    damaged: 'Certains de ses fichiers sont manquants ou endommagés.',
    repair: 'Réparer',
    removingTitle: 'Suppression de Hermes…',
    errors: {
      busy: 'Hermes travaille encore sur cet ordinateur. Réessayez quand il aura terminé.',
      'in-use': 'Un autre programme utilise Hermes sur cet ordinateur. Fermez-le et réessayez.',
      network: 'Le téléchargement s’est arrêté. Vérifiez votre connexion et réessayez.',
      space: 'L’espace disque est insuffisant.',
      verify: 'Le téléchargement était endommagé. Réessayez.',
      incompatible: 'Vos données Hermes enregistrées nécessitent une version plus récente.',
      failed: 'Un problème est survenu. Réessayez.'
    }
  },
  ja: {
    available: 'アプリを閉じていても、このコンピューターで動作する独立したエージェントを追加します。',
    about: (size, installed) => `ダウンロードは ${size}、ディスク使用量は約 ${installed} です。`,
    install: 'インストール',
    existingTitle: 'Hermes はこのコンピューターにすでにあります',
    existing: 'お持ちの Hermes を使用します。更新は引き続きその Hermes 自身が行います。',
    useExisting: '既存のインストールを使用',
    downloadingTitle: 'Hermes をダウンロード中',
    keepChatting: 'チャットはそのまま続けられます。',
    resumes: '接続が切れても、中断したところから再開します。',
    progress: (received, total) => `${received} / ${total}`,
    installingTitle: 'Hermes をインストール中',
    readyTitle: 'このコンピューターの準備ができました',
    ready: 'マシンの一覧に追加されました。リモートのチャットはそのまま残ります。',
    readyWelcome: 'Hermes がインストールされ、ここで使えるようになりました。',
    recoveryTitle: 'このコンピューターの Hermes',
    recovery: 'ここで Hermes が起動しない場合は、このアプリから外せます。',
    fallback: '代わりにこのコンピューターの Hermes を使用できます。',
    open: '開く',
    autostart: 'ログイン時に起動',
    removeTitle: 'このコンピューターから Hermes を削除しますか？',
    remove: 'ここにあるルーティンとボットは停止します。チャット、メモリ、設定は次回のために保持されます。',
    keep: '残す',
    disconnect: '接続を解除',
    disconnectTitle: 'このコンピューターの Hermes との接続を解除しますか？',
    disconnectBody: 'Hermes はこのコンピューターにインストールされたまま残り、このアプリに表示されなくなるだけです。',
    damagedTitle: 'このコンピューターの Hermes は修復が必要です',
    damaged: '一部のファイルが見つからないか、破損しています。',
    repair: '修復',
    removingTitle: 'Hermes を削除中…',
    errors: {
      busy: 'Hermes はこのコンピューターでまだ作業中です。完了してからもう一度お試しください。',
      'in-use':
        '別のプログラムがこのコンピューターの Hermes を使用しています。そのプログラムを閉じてからもう一度お試しください。',
      network: 'ダウンロードが停止しました。接続を確認してもう一度お試しください。',
      space: 'ディスクの空き容量が不足しています。',
      verify: 'ダウンロードしたファイルが破損していました。もう一度お試しください。',
      incompatible: '保存されている Hermes のデータには、より新しいバージョンが必要です。',
      failed: '問題が発生しました。もう一度お試しください。'
    }
  },
  ru: {
    available: 'Добавляет отдельного агента, который работает здесь, даже когда приложение закрыто.',
    about: (size, installed) => `Загрузка ${size}, на диске около ${installed}.`,
    install: 'Установить',
    existingTitle: 'Hermes уже есть на этом компьютере',
    existing: 'Используйте уже установленную копию. Она продолжит обновляться самостоятельно.',
    useExisting: 'Использовать установленную копию',
    downloadingTitle: 'Загрузка Hermes',
    keepChatting: 'Можно продолжать общение в чате.',
    resumes: 'Если соединение прервётся, загрузка продолжится с того же места.',
    progress: (received, total) => `${received} из ${total}`,
    installingTitle: 'Установка Hermes',
    readyTitle: 'Этот компьютер готов',
    ready: 'Теперь он в списке ваших компьютеров. Удалённые чаты остаются на своих местах.',
    readyWelcome: 'Hermes установлен и готов к работе здесь.',
    recoveryTitle: 'Hermes на этом компьютере',
    recovery: 'Если Hermes здесь не запускается, его можно убрать из этого приложения.',
    fallback: 'Вместо этого можно использовать Hermes на этом компьютере.',
    open: 'Открыть',
    autostart: 'Запускать при входе в систему',
    removeTitle: 'Удалить Hermes с этого компьютера?',
    remove: 'Регулярные задачи и боты здесь остановятся. Чаты, память и настройки сохранятся до следующего раза.',
    keep: 'Оставить',
    disconnect: 'Отключить',
    disconnectTitle: 'Отключить Hermes на этом компьютере?',
    disconnectBody: 'Hermes останется установленным на этом компьютере, но не будет отображаться в этом приложении.',
    damagedTitle: 'Hermes на этом компьютере требует восстановления',
    damaged: 'Некоторые его файлы отсутствуют или повреждены.',
    repair: 'Восстановить',
    removingTitle: 'Удаление Hermes…',
    errors: {
      busy: 'Hermes ещё работает на этом компьютере. Повторите попытку, когда он закончит.',
      'in-use': 'Другая программа использует Hermes на этом компьютере. Закройте её и повторите попытку.',
      network: 'Загрузка остановилась. Проверьте подключение и повторите попытку.',
      space: 'Недостаточно места на диске.',
      verify: 'Загруженный файл повреждён. Повторите попытку.',
      incompatible: 'Для сохранённых данных Hermes нужна более новая версия.',
      failed: 'Что-то пошло не так. Повторите попытку.'
    }
  },
  zh: {
    available: '添加一个在此电脑上运行的独立智能体，即使关闭应用也能继续工作。',
    about: (size, installed) => `下载大小 ${size}，占用磁盘空间约 ${installed}。`,
    install: '安装',
    existingTitle: '此电脑上已有 Hermes',
    existing: '使用你已有的版本。它会继续自行更新。',
    useExisting: '使用现有安装',
    downloadingTitle: '正在下载 Hermes',
    keepChatting: '你可以继续聊天。',
    resumes: '如果连接中断，下载会从中断处继续。',
    progress: (received, total) => `${received} / ${total}`,
    installingTitle: '正在安装 Hermes',
    readyTitle: '此电脑已就绪',
    ready: '它现在是你的机器之一。你的远程聊天仍保留在原处。',
    readyWelcome: 'Hermes 已安装，可以在这里使用了。',
    recoveryTitle: '此电脑上的 Hermes',
    recovery: '如果 Hermes 无法在这里启动，你可以将它从此应用中移除。',
    fallback: '你可以改用此电脑上的 Hermes。',
    open: '打开',
    autostart: '登录时启动',
    removeTitle: '要从此电脑移除 Hermes 吗？',
    remove: '这里的例行任务和机器人将停止。你的聊天、记忆和设置会保留到下次使用。',
    keep: '保留',
    disconnect: '断开连接',
    disconnectTitle: '要断开与此电脑上 Hermes 的连接吗？',
    disconnectBody: 'Hermes 仍会安装在此电脑上，只是不再显示在此应用中。',
    damagedTitle: '此电脑上的 Hermes 需要修复',
    damaged: '部分文件缺失或已损坏。',
    repair: '修复',
    removingTitle: '正在移除 Hermes…',
    errors: {
      busy: 'Hermes 仍在此电脑上工作。请在完成后重试。',
      'in-use': '另一个程序正在使用此电脑上的 Hermes。请关闭该程序后重试。',
      network: '下载已停止。请检查网络连接后重试。',
      space: '磁盘空间不足。',
      verify: '下载的文件已损坏。请重试。',
      incompatible: '你保存的 Hermes 数据需要更新的版本。',
      failed: '出了点问题。请重试。'
    }
  },
  'zh-hant': {
    available: '新增一個在這台電腦上運作的獨立代理程式，即使關閉應用程式也能繼續工作。',
    about: (size, installed) => `下載大小 ${size}，佔用磁碟空間約 ${installed}。`,
    install: '安裝',
    existingTitle: '這台電腦上已有 Hermes',
    existing: '使用你現有的版本。它會繼續自行更新。',
    useExisting: '使用現有安裝',
    downloadingTitle: '正在下載 Hermes',
    keepChatting: '你可以繼續聊天。',
    resumes: '如果連線中斷，下載會從中斷處繼續。',
    progress: (received, total) => `${received} / ${total}`,
    installingTitle: '正在安裝 Hermes',
    readyTitle: '這台電腦已就緒',
    ready: '它現在是你的機器之一。你的遠端聊天仍保留在原處。',
    readyWelcome: 'Hermes 已安裝完成，可以在這裡使用了。',
    recoveryTitle: '這台電腦上的 Hermes',
    recovery: '如果 Hermes 無法在這裡啟動，你可以將它從這個應用程式中移除。',
    fallback: '你可以改用這台電腦上的 Hermes。',
    open: '開啟',
    autostart: '登入時啟動',
    removeTitle: '要從這台電腦移除 Hermes 嗎？',
    remove: '這裡的例行任務和機器人將會停止。你的聊天、記憶和設定會保留到下次使用。',
    keep: '保留',
    disconnect: '中斷連線',
    disconnectTitle: '要中斷與這台電腦上 Hermes 的連線嗎？',
    disconnectBody: 'Hermes 仍會安裝在這台電腦上，只是不會再顯示在這個應用程式中。',
    damagedTitle: '這台電腦上的 Hermes 需要修復',
    damaged: '部分檔案遺失或已損毀。',
    repair: '修復',
    removingTitle: '正在移除 Hermes…',
    errors: {
      busy: 'Hermes 仍在這台電腦上工作。請在完成後再試一次。',
      'in-use': '另一個程式正在使用這台電腦上的 Hermes。請關閉該程式後再試一次。',
      network: '下載已停止。請檢查網路連線後再試一次。',
      space: '磁碟空間不足。',
      verify: '下載的檔案已損毀。請再試一次。',
      incompatible: '你儲存的 Hermes 資料需要較新的版本。',
      failed: '發生問題。請再試一次。'
    }
  },
  ar: {
    available: 'يضيف وكيلًا مستقلًا يعمل هنا حتى عندما يكون التطبيق مغلقًا.',
    about: (size, installed) => `حجم التنزيل ${size}، ونحو ${installed} على القرص.`,
    install: 'تثبيت',
    existingTitle: 'Hermes موجود بالفعل على هذا الكمبيوتر',
    existing: 'استخدم النسخة الموجودة لديك. ستحتفظ بتحديثاتها الخاصة.',
    useExisting: 'استخدام النسخة المثبّتة',
    downloadingTitle: 'جارٍ تنزيل Hermes',
    keepChatting: 'يمكنك متابعة الدردشة.',
    resumes: 'إذا انقطع الاتصال، يُستأنف التنزيل من حيث توقف.',
    progress: (received, total) => `${received} من ${total}`,
    installingTitle: 'جارٍ تثبيت Hermes',
    readyTitle: 'هذا الكمبيوتر جاهز',
    ready: 'أصبح الآن أحد أجهزتك. تبقى محادثاتك البعيدة في مكانها.',
    readyWelcome: 'تم تثبيت Hermes وهو جاهز للاستخدام هنا.',
    recoveryTitle: 'Hermes على هذا الكمبيوتر',
    recovery: 'إذا لم يبدأ Hermes هنا، يمكنك إخراجه من هذا التطبيق.',
    fallback: 'يمكنك استخدام Hermes على هذا الكمبيوتر بدلًا من ذلك.',
    open: 'فتح',
    autostart: 'التشغيل عند تسجيل الدخول',
    removeTitle: 'هل تريد إزالة Hermes من هذا الكمبيوتر؟',
    remove: 'ستتوقف المهام الروتينية والروبوتات هنا. ستُحفظ محادثاتك وذاكرتك وإعداداتك للمرة القادمة.',
    keep: 'إبقاء',
    disconnect: 'قطع الاتصال',
    disconnectTitle: 'هل تريد قطع الاتصال بـ Hermes على هذا الكمبيوتر؟',
    disconnectBody: 'سيبقى Hermes مثبّتًا على هذا الكمبيوتر، لكنه لن يظهر في هذا التطبيق.',
    damagedTitle: 'يحتاج Hermes على هذا الكمبيوتر إلى إصلاح',
    damaged: 'بعض ملفاته مفقودة أو تالفة.',
    repair: 'إصلاح',
    removingTitle: 'جارٍ إزالة Hermes…',
    errors: {
      busy: 'لا يزال Hermes يعمل على هذا الكمبيوتر. حاول مرة أخرى عند انتهائه.',
      'in-use': 'يستخدم برنامج آخر Hermes على هذا الكمبيوتر. أغلقه وحاول مرة أخرى.',
      network: 'توقف التنزيل. تحقق من اتصالك وحاول مرة أخرى.',
      space: 'لا توجد مساحة كافية على القرص.',
      verify: 'كان الملف الذي تم تنزيله تالفًا. حاول مرة أخرى.',
      incompatible: 'تحتاج بيانات Hermes المحفوظة إلى إصدار أحدث.',
      failed: 'حدث خطأ ما. حاول مرة أخرى.'
    }
  }
}

export const localAgentCopy = redesignCopy('localAgent', copy)
