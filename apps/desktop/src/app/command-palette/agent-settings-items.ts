import { useStore } from '@nanostores/react'
import { useMemo } from 'react'
import { useLocation } from 'react-router'

import type { Translations } from '@/i18n'
import { Settings2 } from '@/lib/icons'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $settingsScopeProfile } from '@/store/settings-scope'

import { agentSettingsPageHref, agentSettingsSearchDestinations } from '../agent-settings/search-destinations'
import { SETTINGS_ROUTE } from '../routes'

/** The active agent's own settings pages as palette rows (redesign only). */
export function useAgentSettingsItems(
  go: (path: string) => () => void,
  locale: string,
  t: Translations,
  portal: boolean
) {
  const location = useLocation()
  const activeConnectionId = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  const settingsScopeProfile = useStore($settingsScopeProfile)
  const params = new URLSearchParams(location.search)
  // Away from Settings the "Applies to" override is a leftover from the last
  // settings page; the palette describes the app's active agent instead (the
  // same profile the rail's Agent settings row opens).
  const fallbackProfile = location.pathname === SETTINGS_ROUTE ? settingsScopeProfile : activeProfile
  const agentProfile = params.get('agentProfile') ?? fallbackProfile
  const agentConnectionId = params.get('connection') ?? activeConnectionId

  return useMemo(
    () =>
      portal
        ? agentSettingsSearchDestinations(t, locale).map(entry => ({
            detail: entry.description,
            icon: Settings2,
            id: `sp-agent-${entry.id}`,
            keywords: [...entry.keywords, entry.description],
            label: entry.label,
            run: go(agentSettingsPageHref({ connectionId: agentConnectionId, profile: agentProfile }, entry.id))
          }))
        : [],
    [agentConnectionId, agentProfile, go, locale, portal, t]
  )
}
