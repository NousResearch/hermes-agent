import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'
const en = {
    newSessionIn: 'New chat in',
    blank: 'Start blank chat',
    blankHint: 'Uses the default agent on this machine.'
  }

export type NewSessionCopy = typeof en
async function loadNewSessionCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<NewSessionCopy> {
  const mod = await import('./simplified-new-session-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const newSessionCopy = redesignCopyLazy('newSession', en, loadNewSessionCopyLocale)

export function useNewSessionCopy() {
  const { locale } = useI18n()

  return newSessionCopy(locale)
}
