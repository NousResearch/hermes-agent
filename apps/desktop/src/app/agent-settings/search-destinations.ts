import type { Translations } from '@/i18n'

import { agentSettingsCopy } from './copy'
import { agentSettingsLabels } from './labels'
import { agentSettingsEditorCopy } from './settings-copy'
import {
  AGENT_SETTINGS_GROUPS,
  agentSettingsFullHref,
  agentSettingsHref,
  type AgentSettingsSection
} from './settings-routes'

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
  chat: [
    'personality',
    'timezone',
    'time zone',
    'clock',
    'attachments',
    'responses',
    'show reasoning',
    'show thinking'
  ],
  memory: ['memory', 'memory limit', 'context', 'context engine', 'compression', 'long chats', 'remember', 'forget'],
  voice: ['voice', 'speech', 'transcription', 'tts', 'stt', 'microphone', 'dictation', 'call', 'read aloud', 'talk'],
  tools: ['tools', 'toolsets', 'capabilities'],
  skills: ['skills', 'capabilities'],
  plugins: ['plugins', 'extensions'],
  messaging: ['channels', 'telegram', 'discord', 'whatsapp'],
  schedules: ['cron', 'schedules', 'routines'],
  safety: [
    'approvals',
    'approval timeout',
    'permissions',
    'permission',
    'safety',
    'security',
    'privacy',
    'ask first',
    'checkpoints',
    'undo',
    'allowlist',
    'private urls',
    'private addresses',
    'localhost'
  ],
  browser: [
    'browser',
    'logins',
    'vault',
    'credentials',
    'passwords',
    'private urls',
    'private addresses',
    'localhost',
    'real browser profile'
  ],
  providers: ['accounts', 'api keys', 'providers'],
  workspace: ['working directory', 'repo', 'shell', 'files'],
  limits: ['limits', 'runtime', 'terminal backend', 'retries', 'timeouts']
}

/** A plain link to these opens a one-question sheet or a short list, which does not hold most of the
 *  settings their search words name. Search goes to the full page, as the Settings home does. */
const OPENS_SHORTER_VIEW: ReadonlySet<AgentSettingsSection> = new Set(['browser', 'chat', 'memory', 'safety'])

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
  return OPENS_SHORTER_VIEW.has(section) ? agentSettingsFullHref(agent, section) : agentSettingsHref(agent, section)
}
