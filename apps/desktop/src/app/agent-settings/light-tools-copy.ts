import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface Copy {
  title: string
  commands: string
  computerUse: string
  offer: (tools: string, megabytes: number) => string
  downloading: (percent: number) => string
  installed: string
  cancelled: string
  failed: string
  removeFailed: string
}

const copy: Record<BundledLocale, Copy> = {
  en: {
    title: 'Commands and computer use',
    commands: 'Commands',
    computerUse: 'Computer use',
    offer: (tools, megabytes) =>
      `Download ${tools} from GitHub (about ${megabytes} MB) so agents you allow can work on this computer. Installing grants no device access.`,
    downloading: percent => `Downloading… ${percent}%`,
    installed: 'Installed. Available in new chats.',
    cancelled: 'Download cancelled.',
    failed: 'Could not download or verify these tools.',
    removeFailed: 'Could not remove these tools. An agent may still be using them.'
  },
  de: {
    title: 'Befehle und Computernutzung',
    commands: 'Befehle',
    computerUse: 'Computernutzung',
    offer: (tools, megabytes) =>
      `Lade ${tools} von GitHub herunter (etwa ${megabytes} MB), damit freigegebene Agenten auf diesem Computer arbeiten können. Die Installation gewährt keinen Gerätezugriff.`,
    downloading: percent => `Wird heruntergeladen… ${percent} %`,
    installed: 'Installiert. In neuen Chats verfügbar.',
    cancelled: 'Download abgebrochen.',
    failed: 'Diese Werkzeuge konnten nicht heruntergeladen oder überprüft werden.',
    removeFailed: 'Diese Werkzeuge konnten nicht entfernt werden. Möglicherweise nutzt sie noch ein Agent.'
  },
  fr: {
    title: 'Commandes et utilisation de l’ordinateur',
    commands: 'Commandes',
    computerUse: 'Utilisation de l’ordinateur',
    offer: (tools, megabytes) =>
      `Téléchargez ${tools} depuis GitHub (environ ${megabytes} Mo) pour que les agents autorisés puissent travailler sur cet ordinateur. L’installation n’accorde aucun accès à l’appareil.`,
    downloading: percent => `Téléchargement… ${percent} %`,
    installed: 'Installé. Disponible dans les nouvelles discussions.',
    cancelled: 'Téléchargement annulé.',
    failed: 'Impossible de télécharger ou de vérifier ces outils.',
    removeFailed: 'Impossible de supprimer ces outils. Un agent les utilise peut-être encore.'
  },
  es: {
    title: 'Comandos y uso del equipo',
    commands: 'Comandos',
    computerUse: 'Uso del equipo',
    offer: (tools, megabytes) =>
      `Descarga ${tools} de GitHub (unos ${megabytes} MB) para que los agentes autorizados puedan trabajar en este equipo. La instalación no concede acceso al dispositivo.`,
    downloading: percent => `Descargando… ${percent} %`,
    installed: 'Instalado. Disponible en los chats nuevos.',
    cancelled: 'Descarga cancelada.',
    failed: 'No se pudieron descargar o verificar estas herramientas.',
    removeFailed: 'No se pudieron eliminar estas herramientas. Puede que un agente aún las esté usando.'
  },
  pt: {
    title: 'Comandos e uso do computador',
    commands: 'Comandos',
    computerUse: 'Uso do computador',
    offer: (tools, megabytes) =>
      `Faça o download de ${tools} do GitHub (cerca de ${megabytes} MB) para que os agentes que você permitir possam trabalhar neste computador. A instalação não concede acesso ao dispositivo.`,
    downloading: percent => `Fazendo o download… ${percent}%`,
    installed: 'Instalado. Disponível em novos chats.',
    cancelled: 'Download cancelado.',
    failed: 'Não foi possível fazer o download ou verificar estas ferramentas.',
    removeFailed: 'Não foi possível remover estas ferramentas. Talvez um agente ainda as esteja usando.'
  },
  ja: {
    title: 'コマンドとコンピューター操作',
    commands: 'コマンド',
    computerUse: 'コンピューター操作',
    offer: (tools, megabytes) =>
      `GitHub から ${tools} をダウンロードすると（約 ${megabytes} MB）、許可したエージェントがこのコンピューターで作業できます。インストールしてもデバイスへのアクセス権は付与されません。`,
    downloading: percent => `ダウンロード中… ${percent}%`,
    installed: 'インストール済みです。新しいチャットで利用できます。',
    cancelled: 'ダウンロードをキャンセルしました。',
    failed: 'これらのツールをダウンロードまたは検証できませんでした。',
    removeFailed: 'これらのツールを削除できませんでした。エージェントが使用中の可能性があります。'
  },
  zh: {
    title: '命令与电脑操作',
    commands: '命令',
    computerUse: '电脑操作',
    offer: (tools, megabytes) =>
      `从 GitHub 下载 ${tools}（约 ${megabytes} MB），获准的智能体即可在此电脑上工作。安装不会授予设备访问权限。`,
    downloading: percent => `正在下载… ${percent}%`,
    installed: '已安装。可在新聊天中使用。',
    cancelled: '下载已取消。',
    failed: '无法下载或验证这些工具。',
    removeFailed: '无法移除这些工具。可能仍有智能体在使用它们。'
  },
  'zh-hant': {
    title: '命令與電腦操作',
    commands: '命令',
    computerUse: '電腦操作',
    offer: (tools, megabytes) =>
      `從 GitHub 下載 ${tools}（約 ${megabytes} MB），獲准的代理程式即可在此電腦上工作。安裝不會授予裝置存取權。`,
    downloading: percent => `正在下載… ${percent}%`,
    installed: '已安裝。可在新聊天中使用。',
    cancelled: '下載已取消。',
    failed: '無法下載或驗證這些工具。',
    removeFailed: '無法移除這些工具。可能仍有代理程式在使用它們。'
  },
  ru: {
    title: 'Команды и управление компьютером',
    commands: 'Команды',
    computerUse: 'Управление компьютером',
    offer: (tools, megabytes) =>
      `Скачайте ${tools} с GitHub (около ${megabytes} МБ), чтобы разрешённые агенты могли работать на этом компьютере. Установка не даёт доступа к устройству.`,
    downloading: percent => `Загрузка… ${percent}%`,
    installed: 'Установлено. Доступно в новых чатах.',
    cancelled: 'Загрузка отменена.',
    failed: 'Не удалось скачать или проверить эти инструменты.',
    removeFailed: 'Не удалось удалить эти инструменты. Возможно, их ещё использует агент.'
  },
  ar: {
    title: 'الأوامر واستخدام الكمبيوتر',
    commands: 'الأوامر',
    computerUse: 'استخدام الكمبيوتر',
    offer: (tools, megabytes) =>
      `نزّل ${tools} من GitHub (نحو ${megabytes} م.ب) ليتمكن الوكلاء المسموح لهم من العمل على هذا الكمبيوتر. لا يمنح التثبيت أي إذن للوصول إلى الجهاز.`,
    downloading: percent => `جارٍ التنزيل… ${percent}%`,
    installed: 'مُثبّت. متاح في المحادثات الجديدة.',
    cancelled: 'أُلغي التنزيل.',
    failed: 'تعذّر تنزيل هذه الأدوات أو التحقّق منها.',
    removeFailed: 'تعذّرت إزالة هذه الأدوات. ربما لا يزال أحد الوكلاء يستخدمها.'
  }
}

export const lightToolsCopy = redesignCopy('lightTools', copy)
