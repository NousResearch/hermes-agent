import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

interface AgentDirectoryCopy {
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

const COPY: { en: AgentDirectoryCopy } = {
  en: {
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
}

export const agentDirectoryCopy = redesignCopy('agentDirectory', COPY)

export function useAgentDirectoryCopy() {
  const { locale } = useI18n()

  return agentDirectoryCopy(locale)
}
