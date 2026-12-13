import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

const copy = {
  en: { hide: 'Hide navigation', open: 'Open navigation', pin: 'Pin navigation' },
  fr: { hide: 'Masquer la navigation', open: 'Ouvrir la navigation', pin: 'Épingler la navigation' },
  de: { hide: 'Navigation ausblenden', open: 'Navigation öffnen', pin: 'Navigation anheften' },
  es: { hide: 'Ocultar navegación', open: 'Abrir navegación', pin: 'Fijar navegación' },
  ja: { hide: 'ナビゲーションを非表示', open: 'ナビゲーションを開く', pin: 'ナビゲーションを固定' },
  zh: { hide: '隐藏导航', open: '打开导航', pin: '固定导航' },
  'zh-hant': { hide: '隱藏導覽', open: '開啟導覽', pin: '固定導覽' },
  ru: { hide: 'Скрыть навигацию', open: 'Открыть навигацию', pin: 'Закрепить навигацию' },
  ar: { hide: 'إخفاء التنقل', open: 'فتح التنقل', pin: 'تثبيت التنقل' }
} satisfies Record<BundledLocale, { hide: string; open: string; pin: string }>

export const navigationCopy = redesignCopy('globalNavigation', copy)
