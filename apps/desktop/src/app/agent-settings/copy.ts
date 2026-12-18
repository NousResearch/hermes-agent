import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'
const en = {
    back: 'Back to chat',
    overview: 'Overview',
    history: 'History',
    openChat: 'Chat with agent',
    behavior: 'Behavior',
    instructions: 'Instructions',
    channels: 'Channels',
    viewHistory: 'See all in History',
    capabilities: 'Capabilities',
    tools: 'Tools',
    skills: 'Skills',
    connectors: 'Connectors & MCP',
    memory: 'Memory',
    provider: 'Provider',
    connections: 'Connections',
    voice: 'Voice',
    model: 'Model',
    primary: 'Primary',
    fallbacks: 'Fallbacks',
    approvals: 'Access',
    approvalMode: 'Approval mode',
    recent: 'Recent activity',
    openAgent: 'Open agent',
    openAgentDescription: 'Open this agent to see its overview and change its settings.',
    unavailable: 'Unavailable',
    retry: 'Retry',
    configured: 'Configured',
    connected: 'Connected',
    disconnected: 'Disconnected'
  }

export type AgentSettingsCopy = typeof en
async function loadAgentSettingsCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<AgentSettingsCopy> {
  const mod = await import('./copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const agentSettingsCopy = redesignCopyLazy('agentSettings', en, loadAgentSettingsCopyLocale)

export function useAgentSettingsCopy() {
  const { locale } = useI18n()

  return agentSettingsCopy(locale)
}
