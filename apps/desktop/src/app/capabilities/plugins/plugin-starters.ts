import type { SettingsOwner } from '@/app/settings/profile-scope'
import { seedFreshChatDraft } from '@/store/composer-seed'
import { $activeProfile } from '@/store/profile'

import type { StarterReadiness } from '../catalog/catalog-starters'

import type { PluginPackage } from './plugin-packages'

/** Whether the agent this page manages can use a plugin now. A package is "off" when the half
 *  that serves the agent is off: its agent half, or a desktop-only package's desktop half. Until
 *  the installed list has loaded for this agent, a missing package is unknown, not uninstalled. */
export function pluginStarterReadiness(pkg: PluginPackage | undefined, installedListLoaded = true): StarterReadiness {
  if (!pkg && !installedListLoaded) {
    return 'checking'
  }

  if (!pkg || pkg.agentMissingInProfile) {
    return 'uninstalled'
  }

  const on = pkg.agent ? pkg.agent.status === 'enabled' : pkg.desktop?.status !== 'disabled'

  return on ? 'ready' : 'off'
}

/** Opens a new chat with the agent this page manages and stages `prompt` there as an editable
 *  draft. Installing, enabling and sending stay the user's own steps. */
export async function stagePluginStarter(
  owner: SettingsOwner | undefined,
  profile: null | string | undefined,
  prompt: string
) {
  const agent = {
    connectionId: owner?.connectionId ?? null,
    profile: owner?.profile ?? profile ?? $activeProfile.get()
  }
  // Loaded on use: the new-chat model reaches the session shell, which imports the plugin SDK this
  // page is itself reachable from; a static import closes that cycle and breaks the SDK's exports.
  const { startSimplifiedAgentSession } = await import('@/app/chat/sidebar/simplified-new-session-model')

  seedFreshChatDraft(prompt)
  startSimplifiedAgentSession(agent)
}
