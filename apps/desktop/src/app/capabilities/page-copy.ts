import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
const en = [
    'Everything Hermes can use: what exists, what’s allowed, and what’s signed in.',
    ' To turn something on or off for one agent, open ',
    '.'
  ]

export type CapabilitiesPageDescription = typeof en
async function loadCapabilitiesPageDescriptionLocale(locale: Exclude<BundledLocale, 'en'>): Promise<CapabilitiesPageDescription> {
  const mod = await import('./page-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export interface CapabilitiesPageCopy {
  what: string
  /** Text before the inline "Agent settings" link; absent where the switches are on this page. */
  beforeAgentSettings?: string
  /** Text after the link (the sentence's full stop, or its locale's equivalent). */
  afterAgentSettings?: string
}

export const capabilitiesPageDescription = redesignCopyLazy('capabilitiesPage', en, loadCapabilitiesPageDescriptionLocale)

export function useCapabilitiesPageCopy(managedHere = false): CapabilitiesPageCopy {
  const { locale } = useI18n()
  const [what, before, after] = capabilitiesPageDescription(locale)

  return managedHere ? { what } : { what, beforeAgentSettings: before, afterAgentSettings: after }
}
