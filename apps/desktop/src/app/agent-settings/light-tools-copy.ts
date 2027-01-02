import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface Copy {
  title: string
  commands: string
  installed: string
  cancelled: string
  failed: string
  removeFailed: string
}

const copy: Record<BundledLocale, Copy> = {
  en: {
    title: 'Commands and computer use',
    commands: 'Commands',
    installed: 'Installed. Available in new chats.',
    cancelled: 'Cancelled.',
    failed: 'Could not set up these tools.',
    removeFailed: 'Could not remove these tools. An agent may still be using them.'
  },
  de: {
    title: 'Befehle und Computernutzung',
    commands: 'Befehle',
    installed: 'Installiert. In neuen Chats verfügbar.',
    cancelled: 'Abgebrochen.',
    failed: 'Diese Werkzeuge konnten nicht eingerichtet werden.',
    removeFailed: 'Diese Werkzeuge konnten nicht entfernt werden. Möglicherweise nutzt sie noch ein Agent.'
  },
  fr: {
    title: 'Commandes et utilisation de l’ordinateur',
    commands: 'Commandes',
    installed: 'Installé. Disponible dans les nouvelles discussions.',
    cancelled: 'Annulé.',
    failed: 'Impossible de configurer ces outils.',
    removeFailed: 'Impossible de supprimer ces outils. Un agent les utilise peut-être encore.'
  },
  es: {
    title: 'Comandos y uso del equipo',
    commands: 'Comandos',
    installed: 'Instalado. Disponible en los chats nuevos.',
    cancelled: 'Cancelado.',
    failed: 'No se pudieron preparar estas herramientas.',
    removeFailed: 'No se pudieron eliminar estas herramientas. Puede que un agente aún las esté usando.'
  },
  ja: {
    title: 'コマンドとコンピューター操作',
    commands: 'コマンド',
    installed: 'インストール済みです。新しいチャットで利用できます。',
    cancelled: 'キャンセルしました。',
    failed: 'これらのツールを準備できませんでした。',
    removeFailed: 'これらのツールを削除できませんでした。エージェントが使用中の可能性があります。'
  },
  zh: {
    title: '命令与电脑操作',
    commands: '命令',
    installed: '已安装。可在新聊天中使用。',
    cancelled: '已取消。',
    failed: '无法设置这些工具。',
    removeFailed: '无法移除这些工具。可能仍有智能体在使用它们。'
  },
  'zh-hant': {
    title: '命令與電腦操作',
    commands: '命令',
    installed: '已安裝。可在新聊天中使用。',
    cancelled: '已取消。',
    failed: '無法設定這些工具。',
    removeFailed: '無法移除這些工具。可能仍有代理程式在使用它們。'
  },
  ru: {
    title: 'Команды и управление компьютером',
    commands: 'Команды',
    installed: 'Установлено. Доступно в новых чатах.',
    cancelled: 'Отменено.',
    failed: 'Не удалось подготовить эти инструменты.',
    removeFailed: 'Не удалось удалить эти инструменты. Возможно, их ещё использует агент.'
  },
  ar: {
    title: 'الأوامر واستخدام الكمبيوتر',
    commands: 'الأوامر',
    installed: 'مُثبّت. متاح في المحادثات الجديدة.',
    cancelled: 'أُلغي.',
    failed: 'تعذّر إعداد هذه الأدوات.',
    removeFailed: 'تعذّرت إزالة هذه الأدوات. ربما لا يزال أحد الوكلاء يستخدمها.'
  }
}

export const lightToolsCopy = redesignCopy('lightTools', copy)
