import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

export interface AgentDirectoryCopy {
  addSection: string
  createAgent: string
  importAgent: string
  sectionDialog: {
    create: string
    helper: string
    name: string
    title: string
  }
}
const en: AgentDirectoryCopy = {
    addSection: 'Add section',
    importAgent: 'Import agent from file…',
    createAgent: 'Create agent',
    sectionDialog: {
      title: 'Add section',
      name: 'Section name',
      create: 'Create section',
      helper:
        "Organize agents under a heading, like Clients. After you create it, use an agent's menu to move it here."
    }
  }
async function loadAgentDirectoryCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<AgentDirectoryCopy> {
  const mod = await import('./directory-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const agentDirectoryCopy = redesignCopyLazy('agentDirectory', en, loadAgentDirectoryCopyLocale)

export function useAgentDirectoryCopy() {
  const { locale } = useI18n()

  return agentDirectoryCopy(locale)
}
