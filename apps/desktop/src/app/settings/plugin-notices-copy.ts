import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** Option names of `plugins.auto_update_notifications`, keyed by the values the backend accepts. */
const COPY: Record<BundledLocale, Record<'actionable' | 'all' | 'off', string>> = {
  en: { all: 'Every update', actionable: 'Only problems and reviews', off: 'Never' },
  fr: { all: 'Chaque mise à jour', actionable: 'Problèmes et revues uniquement', off: 'Jamais' },
  de: { all: 'Jedes Update', actionable: 'Nur Probleme und Prüfungen', off: 'Nie' },
  es: { all: 'Cada actualización', actionable: 'Solo problemas y revisiones', off: 'Nunca' },
  ja: { all: 'すべての更新', actionable: '問題と要確認のみ', off: '表示しない' },
  zh: { all: '每次更新', actionable: '仅问题和待审核', off: '从不' },
  'zh-hant': { all: '每次更新', actionable: '僅問題與待審查', off: '永不' },
  ru: { all: 'Каждое обновление', actionable: 'Только проблемы и проверки', off: 'Никогда' },
  ar: { all: 'كل تحديث', actionable: 'المشكلات والمراجعات فقط', off: 'أبدًا' }
}

export const pluginNoticesCopy = redesignCopy('pluginNotices', COPY)

export function usePluginNoticesCopy() {
  const { locale } = useI18n()

  return pluginNoticesCopy(locale)
}
