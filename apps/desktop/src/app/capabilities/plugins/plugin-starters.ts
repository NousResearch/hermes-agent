import { startSimplifiedAgentSession } from '@/app/chat/sidebar/simplified-new-session-model'
import type { SettingsOwner } from '@/app/settings/profile-scope'
import { seedFreshChatDraft } from '@/store/composer'
import { $activeProfile } from '@/store/profile'

import type { StarterReadiness } from '../catalog/catalog-starters'

import type { PluginPackage } from './plugin-packages'

/** Whether the agent this page manages can use a plugin now. A package is "off" when the half
 *  that serves the agent is off: its agent half, or a desktop-only package's desktop half. */
export function pluginStarterReadiness(pkg: PluginPackage | undefined): StarterReadiness {
  if (!pkg || pkg.agentMissingInProfile) {
    return 'uninstalled'
  }

  const on = pkg.agent ? pkg.agent.status === 'enabled' : pkg.desktop?.status !== 'disabled'

  return on ? 'ready' : 'off'
}

/** Opens a new chat with the agent this page manages and stages `prompt` there as an editable
 *  draft. Installing, enabling and sending stay the user's own steps. */
export function stagePluginStarter(owner: SettingsOwner | undefined, profile: null | string | undefined, prompt: string) {
  startSimplifiedAgentSession({
    connectionId: owner?.connectionId ?? null,
    profile: owner?.profile ?? profile ?? $activeProfile.get()
  })
  seedFreshChatDraft(prompt)
}
