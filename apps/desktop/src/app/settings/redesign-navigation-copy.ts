import type { BundledLocale } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'

/** Destination names of the redesigned global Settings rail (Figma 856:1834). Classic keeps its own. */
export interface RedesignNavigationCopy {
  accountPlan: string
  models: string
  gateways: string
  sessions: string
  about: string
  agentSettings: string
  agentSettingsDescription: string
}
const en: RedesignNavigationCopy = {
    accountPlan: 'Account & Plan',
    models: 'Models',
    gateways: 'Machines',
    sessions: 'Chats & History',
    about: 'About & Updates',
    agentSettings: 'Agent settings',
    agentSettingsDescription: 'Model, safety, memory and more, per agent'
  }
async function loadRedesignNavigationCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<RedesignNavigationCopy> {
  const mod = await import('./redesign-navigation-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const redesignNavigationCopy = redesignCopyLazy('settingsNavigation', en, loadRedesignNavigationCopyLocale)
