import type { Translations } from '@/i18n'

import { agentSettingsCopy } from './copy'
import { agentSettingsEditorCopy } from './settings-copy'
import type { AgentSettingsSection } from './settings-routes'

export type AgentSettingsLabels = Record<
  AgentSettingsSection | 'agent' | 'behavior' | 'capabilities' | 'access' | 'runtime',
  string
>

/** The section and group names the agent settings menu and page headings share. */
export function agentSettingsLabels(t: Translations, locale: string): AgentSettingsLabels {
  const c = agentSettingsEditorCopy(locale)
  const a = agentSettingsCopy(locale)

  return {
    agent: t.sidebar.filter.profile,
    behavior: a.behavior,
    capabilities: a.capabilities,
    access: c.access,
    runtime: c.runtime,
    general: c.general,
    instructions: a.instructions,
    model: a.model,
    chat: t.settings.sections.chat,
    memory: t.settings.sections.memory,
    voice: a.voice,
    tools: a.tools,
    skills: a.skills,
    plugins: t.skills.tabPlugins,
    messaging: t.sidebar.nav.messaging,
    schedules: t.cron.title,
    safety: c.safety,
    browser: c.browser,
    providers: c.providers,
    workspace: t.settings.sections.workspace,
    limits: c.limits,
    'tools-advanced': a.tools
  }
}
