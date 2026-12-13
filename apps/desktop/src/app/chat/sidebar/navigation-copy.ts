import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

const copy = {
  en: { hide: 'Hide navigation', show: 'Show navigation' },
  fr: { hide: 'Masquer la navigation', show: 'Afficher la navigation' },
  de: { hide: 'Navigation ausblenden', show: 'Navigation einblenden' },
  es: { hide: 'Ocultar navegación', show: 'Mostrar navegación' },
  ja: { hide: 'ナビゲーションを非表示', show: 'ナビゲーションを表示' },
  zh: { hide: '隐藏导航', show: '显示导航' },
  'zh-hant': { hide: '隱藏導覽', show: '顯示導覽' },
  ru: { hide: 'Скрыть навигацию', show: 'Показать навигацию' },
  ar: { hide: 'إخفاء التنقل', show: 'إظهار التنقل' }
} satisfies Record<BundledLocale, { hide: string; show: string }>

export const navigationCopy = redesignCopy('globalNavigation', copy)
