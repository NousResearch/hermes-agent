import type { Translations } from '@/i18n'

import { SETTINGS_ROUTE } from '../routes'

import { agentSettingsCopy } from './copy'
import { agentSettingsLabels } from './labels'
import { agentSettingsEditorCopy } from './settings-copy'
import { AGENT_SETTINGS_GROUPS, AGENT_SETTINGS_PAGES, type AgentSettingsSection } from './settings-routes'

export interface AgentSettingsSearchDestination {
  description: string
  group: string
  id: AgentSettingsSection
  keywords: string[]
  label: string
}

const SECTION_KEYWORDS: Partial<Record<AgentSettingsSection, string[]>> = {
  general: ['name', 'color', 'identity', 'profile'],
  instructions: ['system prompt', 'soul', 'persona', 'prompt', 'behaviour'],
  model: ['ai model', 'llm', 'main model', 'provider', 'reasoning', 'fallbacks'],
  chat: ['personality', 'timezone', 'attachments', 'responses'],
  memory: ['memory', 'context', 'compression', 'long chats'],
  voice: ['voice', 'speech', 'transcription', 'tts', 'stt'],
  tools: ['tools', 'toolsets', 'capabilities'],
  skills: ['skills', 'capabilities'],
  plugins: ['plugins', 'extensions'],
  messaging: ['channels', 'telegram', 'discord', 'whatsapp'],
  schedules: ['cron', 'schedules', 'routines'],
  safety: ['approvals', 'permissions', 'safety'],
  browser: ['browser', 'logins', 'vault', 'credentials'],
  providers: ['accounts', 'api keys', 'providers'],
  workspace: ['working directory', 'repo', 'shell', 'files'],
  limits: ['limits', 'runtime', 'terminal backend', 'retries', 'timeouts']
}

/** One searchable row per agent settings page, labelled with where the page lives. */
export function agentSettingsSearchDestinations(t: Translations, locale: string): AgentSettingsSearchDestination[] {
  const labels = agentSettingsLabels(t, locale)
  const descriptions = agentSettingsEditorCopy(locale).descriptions
  const agentCopy = agentSettingsCopy(locale)
  const prefix = t.settings.search.agentPrefix
  // Settings calls this section "Memory & Context"; the agent's own page and
  // its palette row prefer the shorter name.
  const name = (section: AgentSettingsSection) => (section === 'memory' ? agentCopy.memory : labels[section])

  return AGENT_SETTINGS_GROUPS.flatMap(([group, sections]) =>
    sections.map(section => ({
      description: descriptions[section],
      group,
      id: section,
      keywords: ['agent', 'agent settings', name(section), group, section, ...(SECTION_KEYWORDS[section] ?? [])],
      label: `${prefix} · ${name(section)}`
    }))
  )
}

/** The route that opens one section on the agent the settings palette is describing. */
export function agentSettingsPageHref(
  agent: { connectionId?: null | string; profile: string },
  section: AgentSettingsSection
): string {
  const params = new URLSearchParams({ agentProfile: agent.profile, panel: 'settings' })

  if (agent.connectionId) {
    params.set('connection', agent.connectionId)
  }

  params.set('tab', AGENT_SETTINGS_PAGES[section].configLink ? `config:${section}` : `agent:${section}`)

  return `${SETTINGS_ROUTE}?${params}`
}
