import type { SettingsOwner } from '@/app/settings/profile-scope'
import type { StarterDraftNotice } from '@/store/composer-seed'
import { $activeProfile } from '@/store/profile'

import type { StarterReadiness } from '../catalog/catalog-starters'
import { stageStarterDraft } from '../catalog/stage-starter'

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
 *  draft, through the route every starter shares. */
export function stagePluginStarter(
  owner: SettingsOwner | undefined,
  profile: null | string | undefined,
  prompt: string,
  notice?: StarterDraftNotice
) {
  return stageStarterDraft(
    { connectionId: owner?.connectionId ?? null, profile: owner?.profile ?? profile ?? $activeProfile.get() },
    prompt,
    notice
  )
}
