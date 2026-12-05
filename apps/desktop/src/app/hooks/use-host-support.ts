import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'

import { getStatus, type ProfileScope, profileScopeKey } from '@/hermes'
import { $activeConnectionId } from '@/store/connections'
import type { StatusResponse } from '@/types/hermes'

/** What the machine running Hermes can do, as its `/api/status` advertises. A cloud agent keeps its
 *  settings in remote configuration and has no user browser, so the settings that need either are
 *  shown disabled there, with the reason, instead of failing after the user acts. */
export interface HostSupport {
  /** Backup, restore and transfer copy config.yaml; false on a backend that has none. */
  configFile: boolean
  /** `browser.use_real_profile` finds a supported default Chromium, with a profile, on that machine. */
  realBrowserProfile: boolean
  /** Why it does not, when the backend says. */
  realBrowserProfileBlocker?: StatusResponse['real_browser_profile_blocker']
}

/** Only an explicit `false` turns a feature off: an older backend that does not report a field keeps
 *  every control it always had, and so does a status read that has not answered yet. */
export function hostSupportFromStatus(status: null | Partial<StatusResponse> | undefined): HostSupport {
  return {
    configFile: status?.config_file_tooling !== false,
    realBrowserProfile: status?.real_browser_profile !== false,
    realBrowserProfileBlocker: status?.real_browser_profile_blocker
  }
}

export function useHostSupport(profile?: ProfileScope): HostSupport {
  const connectionId = useStore($activeConnectionId)

  const { data } = useQuery({
    queryKey: ['host-support', connectionId ?? '', profileScopeKey(profile)],
    queryFn: () => getStatus(profile),
    // The fix for a disabled control happens outside Hermes (open the browser once, install one),
    // so coming back to the window always asks again, fresh or not; the app default never does.
    refetchOnWindowFocus: 'always',
    staleTime: 60_000
  })

  return hostSupportFromStatus(data)
}
