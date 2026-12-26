import { useStore } from '@nanostores/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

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
  /** Config blocks whose entries a save can remove. Empty until the backend says, on one too old
   *  to know (its merge keeps a removed entry) and on a package-managed config it never writes. */
  configUnset: readonly string[]
  /** Response-style traits the runtime applies to new chats. Empty until the backend says, and on
   *  one too old to apply them (it would save the setting and ignore it). */
  responseStyleTraits: readonly string[]
}

/** Only an explicit `false` turns a feature off: an older backend that does not report a field keeps
 *  every control it always had, and so does a status read that has not answered yet. `configUnset`
 *  and `responseStyleTraits` are the exceptions: they gate controls only their backend can honour. */
export function hostSupportFromStatus(status: null | Partial<StatusResponse> | undefined): HostSupport {
  return {
    configFile: status?.config_file_tooling !== false,
    configUnset: status?.config_unset ?? [],
    realBrowserProfile: status?.real_browser_profile !== false,
    realBrowserProfileBlocker: status?.real_browser_profile_blocker,
    responseStyleTraits: status?.response_style_traits ?? []
  }
}

function pinnedConnectionId(profile: ProfileScope | undefined): string | undefined {
  return (profile && typeof profile === 'object' && profile.connectionId?.trim()) || undefined
}

/** A query about the machine one gateway runs on: its cache slot names that gateway (an explicit pin,
 *  else the active one), and its fetch can never store another gateway's answer there.
 *
 *  `$activeConnectionId.listen` invalidates these queries in the same turn it publishes a new id,
 *  after the request scope already moved, so the observer of the slot being left refetches once
 *  more. Unguarded, that ambient fetch would write the new gateway's answer into the old slot. The
 *  leaving refetch keeps what the slot holds, or, with nothing cached, asks the gateway it names. */
export function useHostScopedQuery<T>(
  root: string,
  profile: ProfileScope | undefined,
  fetch: (scope?: ProfileScope) => Promise<T>,
  options: { enabled?: boolean; refetchOnWindowFocus?: 'always' | boolean; staleTime: number }
) {
  const activeId = useStore($activeConnectionId)
  const queryClient = useQueryClient()
  const pinned = pinnedConnectionId(profile)
  const connectionId = pinned ?? activeId
  const queryKey = [root, connectionId ?? '', profileScopeKey(profile)]

  return useQuery({
    ...options,
    queryKey,
    queryFn: () => {
      if (pinned || !connectionId || $activeConnectionId.get() === connectionId) {
        return fetch(profile)
      }

      const cached = queryClient.getQueryData<T>(queryKey)

      if (cached !== undefined) {
        return cached
      }

      return fetch(profile && typeof profile === 'object' ? { ...profile, connectionId } : { connectionId, profile })
    }
  })
}

/** `pending` is true until the first status read settles: the defaults keep every control on, so a
 *  surface whose control starts work (Back up, the Transfer sign-in) holds it until the answer. */
export function useHostSupport(profile?: ProfileScope): HostSupport & { pending: boolean } {
  const { data, isPending } = useHostScopedQuery('host-support', profile, getStatus, {
    // The fix for a disabled control happens outside Hermes (open the browser once, install one),
    // so coming back to the window always asks again, fresh or not; the app default never does.
    refetchOnWindowFocus: 'always',
    staleTime: 60_000
  })

  return { ...hostSupportFromStatus(data), pending: isPending }
}
