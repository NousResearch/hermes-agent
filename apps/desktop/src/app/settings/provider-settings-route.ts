import { getApiRequestProfile } from '@/api/client'
import { SETTINGS_ROUTE } from '@/app/routes'
import { ENGINE_KEY, type LiveEngineMode } from '@/lib/voice-live'
import { normalizeProfileKey } from '@/store/profile'
import { $settingsScopeOverride, setSettingsScope } from '@/store/settings-scope'

import { type SettingsOwner, settingsOwnerElsewhere } from './profile-scope'
import type { ProviderView } from './providers-settings'

export interface ProviderSettingsOwner {
  connectionId?: null | string
  profile?: null | string
}

/** API keys of a chat's agent, on the card a live voice engine reads its key from. */
export const engineKeySettings = (mode: LiveEngineMode, owner?: null | ProviderSettingsOwner) =>
  providerSettingsRoute(owner ?? {}, { key: ENGINE_KEY[mode], view: 'keys' })

/** One agent's accounts on the page that is pinned to it, whichever agent the window works in. */
export function pinnedProviderSettingsRoute({ connectionId, profile }: SettingsOwner): string {
  const params = new URLSearchParams({ agentProfile: profile, panel: 'settings', pview: 'accounts', tab: 'providers' })

  if (connectionId) {
    params.set('connection', connectionId)
  }

  return `${SETTINGS_ROUTE}?${params}`
}

/** The provider settings of one agent on one machine, for links that start in its chat. App Settings follows the
 *  window: it can show another agent of the window's machine ("Applies to"), but never another machine, and Local
 *  Models only the window's own agent. Anything else opens the page pinned to that agent, which names it. A blank
 *  profile is not the agent called default: it pins nobody, and the page follows the window. */
export function providerSettingsRoute(
  { connectionId, profile }: ProviderSettingsOwner,
  { key, view }: { key?: string; view?: ProviderView } = {}
): string {
  const params = new URLSearchParams({ tab: 'providers' })

  if (view) {
    params.set('pview', view)
  }

  if (key) {
    params.set('key', key)
  }

  const agent = profile?.trim() && normalizeProfileKey(profile)

  if (!agent) {
    $settingsScopeOverride.set(null)

    return `${SETTINGS_ROUTE}?${params}`
  }

  const owner = { connectionId: connectionId ?? undefined, profile: agent }

  if (settingsOwnerElsewhere(owner) || (view === 'local' && agent !== normalizeProfileKey(getApiRequestProfile()))) {
    params.set('panel', 'settings')
    params.set('agentProfile', agent)

    if (connectionId) {
      params.set('connection', connectionId)
    }
  } else {
    setSettingsScope(agent)
  }

  return `${SETTINGS_ROUTE}?${params}`
}
