import type { BundledLocale } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

const copy = {
  en: {
    locked: 'Set by your administrator, so it can’t be changed here.',
    notKept: 'That machine didn’t keep the change. This is its current value.',
    openInSettings: 'Open in Settings'
  },
  fr: {
    locked: 'Défini par votre administrateur : non modifiable ici.',
    notKept: 'Cette machine n’a pas conservé la modification. Voici sa valeur actuelle.',
    openInSettings: 'Ouvrir dans Réglages'
  },
  de: {
    locked: 'Von Ihrem Administrator festgelegt und hier nicht änderbar.',
    notKept: 'Dieser Rechner hat die Änderung nicht übernommen. Das ist der aktuelle Wert.',
    openInSettings: 'In Einstellungen öffnen'
  },
  es: {
    locked: 'Lo define tu administrador, así que no se puede cambiar aquí.',
    notKept: 'Esa máquina no guardó el cambio. Este es su valor actual.',
    openInSettings: 'Abrir en Ajustes'
  },
  ja: {
    locked: '管理者が設定しているため、ここでは変更できません。',
    notKept: 'そのマシンでは変更が保存されませんでした。表示されているのは現在の値です。',
    openInSettings: '設定で開く'
  },
  zh: {
    locked: '由管理员设定，无法在此更改。',
    notKept: '那台机器没有保留此更改。当前显示的是它的实际值。',
    openInSettings: '在设置中打开'
  },
  'zh-hant': {
    locked: '由管理員設定，無法在此變更。',
    notKept: '那台機器沒有保留此變更。目前顯示的是它的實際值。',
    openInSettings: '在設定中開啟'
  },
  ru: {
    locked: 'Задано администратором, изменить здесь нельзя.',
    notKept: 'Этот компьютер не сохранил изменение. Показано его текущее значение.',
    openInSettings: 'Открыть в настройках'
  },
  ar: {
    locked: 'حدّده المسؤول، لذا لا يمكن تغييره هنا.',
    notKept: 'لم يحتفظ ذلك الجهاز بالتغيير. هذه قيمته الحالية.',
    openInSettings: 'فتح في الإعدادات'
  }
} satisfies Record<BundledLocale, Record<string, string>>

export const settingDirectiveCopy = redesignCopy('settingDirective', copy)
