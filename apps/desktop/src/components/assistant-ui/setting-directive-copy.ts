import type { BundledLocale } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

const copy = {
  en: {
    locked: 'Set by your administrator, so it can’t be changed here.',
    openInSettings: 'Open in Settings'
  },
  fr: {
    locked: 'Défini par votre administrateur : non modifiable ici.',
    openInSettings: 'Ouvrir dans Réglages'
  },
  de: {
    locked: 'Von Ihrem Administrator festgelegt und hier nicht änderbar.',
    openInSettings: 'In Einstellungen öffnen'
  },
  es: {
    locked: 'Lo define tu administrador, así que no se puede cambiar aquí.',
    openInSettings: 'Abrir en Ajustes'
  },
  ja: {
    locked: '管理者が設定しているため、ここでは変更できません。',
    openInSettings: '設定で開く'
  },
  zh: {
    locked: '由管理员设定，无法在此更改。',
    openInSettings: '在设置中打开'
  },
  'zh-hant': {
    locked: '由管理員設定，無法在此變更。',
    openInSettings: '在設定中開啟'
  },
  ru: {
    locked: 'Задано администратором, изменить здесь нельзя.',
    openInSettings: 'Открыть в настройках'
  },
  ar: {
    locked: 'حدّده المسؤول، لذا لا يمكن تغييره هنا.',
    openInSettings: 'فتح في الإعدادات'
  }
} satisfies Record<BundledLocale, Record<string, string>>

export const settingDirectiveCopy = redesignCopy('settingDirective', copy)
