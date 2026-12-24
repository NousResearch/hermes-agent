import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** Single-field title slice of `designSystemCopy` so the ⌘K palette row can stay
 *  eager without pulling the full 28 KB design-system copy catalog into boot. */
export const DESIGN_SYSTEM_TITLE: Record<BundledLocale, string> = {
  en: 'Design system',
  fr: 'Système de design',
  de: 'Designsystem',
  es: 'Sistema de diseño',
  ja: 'デザインシステム',
  zh: '设计系统',
  'zh-hant': '設計系統',
  ru: 'Дизайн-система',
  ar: 'نظام التصميم'
}

const TITLE_COPY = {
  en: { title: DESIGN_SYSTEM_TITLE.en },
  fr: { title: DESIGN_SYSTEM_TITLE.fr },
  de: { title: DESIGN_SYSTEM_TITLE.de },
  es: { title: DESIGN_SYSTEM_TITLE.es },
  ja: { title: DESIGN_SYSTEM_TITLE.ja },
  zh: { title: DESIGN_SYSTEM_TITLE.zh },
  'zh-hant': { title: DESIGN_SYSTEM_TITLE['zh-hant'] },
  ru: { title: DESIGN_SYSTEM_TITLE.ru },
  ar: { title: DESIGN_SYSTEM_TITLE.ar }
} satisfies Record<BundledLocale, { title: string }>

export const designSystemTitleCopy = redesignCopy('designSystem', TITLE_COPY)
