import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'
const en = {
    disconnectedTitle: '{name} is disconnected',
    disconnectedHelp: 'Messages sent there won’t reach this agent until you reconnect.',
    duplicate: 'Duplicate agent',
    setDefault: 'Set as default agent',
    openInNewWindow: 'Open agent in new window',
    copyPath: 'Copy agent folder path',
    defaultUnavailable: 'Setting a default agent is unavailable for this machine in this app.'
  }

export type OverviewActionsCopy = typeof en
async function loadOverviewActionsCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<OverviewActionsCopy> {
  const mod = await import('./overview-actions-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const overviewActionsCopy = redesignCopyLazy('overviewActions', en, loadOverviewActionsCopyLocale)

export function useOverviewActionsCopy() {
  const { locale } = useI18n()

  return overviewActionsCopy(locale)
}
