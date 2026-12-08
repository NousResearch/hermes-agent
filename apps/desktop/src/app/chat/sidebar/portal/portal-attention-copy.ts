import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** The attention-first sidebar's Active caption and its filter-menu toggle (Working reuses the
 *  status filter's label). */
const copy = {
  en: { active: 'Active', toggle: 'Active and Working sections' },
  fr: { active: 'Actives', toggle: 'Sections Actives et En cours' },
  de: { active: 'Aktiv', toggle: 'Bereiche Aktiv und In Arbeit' },
  es: { active: 'Activos', toggle: 'Secciones Activos y Trabajando' },
  zh: { active: '活跃', toggle: '活跃与运行中分区' },
  'zh-hant': { active: '活躍', toggle: '活躍與運作中分區' },
  ja: { active: 'アクティブ', toggle: 'アクティブと実行中のセクション' },
  ru: { active: 'Активные', toggle: 'Разделы «Активные» и «В работе»' },
  ar: { active: 'نشطة', toggle: 'قسما النشطة وقيد العمل' }
} satisfies Record<BundledLocale, { active: string; toggle: string }>

export const portalAttentionCopy = redesignCopy('portalAttention', copy)

export function usePortalAttentionCopy() {
  return portalAttentionCopy(useI18n().locale)
}
