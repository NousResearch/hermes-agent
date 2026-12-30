import { getApiRequestProfile } from '@/api/client'
import { SETTINGS_ROUTE } from '@/app/routes'
import { normalizeProfileKey } from '@/store/profile'
import { setSettingsScope } from '@/store/settings-scope'

import { settingsOwnerElsewhere } from './profile-scope'
import type { ProviderView } from './providers-settings'

export interface ProviderSettingsOwner {
  connectionId?: null | string
  profile?: null | string
}

/** The provider settings of one agent on one machine, for links that start in its chat. App Settings follows the
 *  window: it can show another agent of the window's machine ("Applies to"), but never another machine, and Local
 *  Models only the window's own agent. Anything else opens the page pinned to that agent, which names it. */
export function providerSettingsRoute(
  { connectionId, profile }: ProviderSettingsOwner,
  { key, view }: { key?: string; view?: ProviderView } = {}
): string {
  const agent = normalizeProfileKey(profile)
  const owner = { connectionId: connectionId ?? undefined, profile: agent }
  const params = new URLSearchParams({ tab: 'providers' })

  if (view) {
    params.set('pview', view)
  }

  if (key) {
    params.set('key', key)
  }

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
