import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { $pluginRecords } from '@/contrib/plugins-store'
import { getMessagingPlatforms, type ProfileScope, profileScopeKey } from '@/hermes'
import { getServers, serverEnabled } from '@/lib/mcp-servers'
import { platformInUse } from '@/lib/platform-status'
import {
  $agentPlugins,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  $agentPluginsStatus,
  isDesktopRelevantPlugin,
  loadAgentPlugins
} from '@/store/agent-plugins'
import { $platformsChangeTick } from '@/store/live-sync'
import { $gatewayState } from '@/store/session'

import { useHermesConfigRecord } from '../hooks/use-config-record'
import { useSettingsOwner } from '../settings/profile-scope'
import { useSettingsGatewayRequest } from '../settings/settings-owner-request'

import { joinLocalServers } from './connectors/data/join'
import { useProviderApps } from './connectors/data/provider-apps'
import { useConnectorsListQuery, usePluginServers } from './connectors/data/queries'
import { isConnectorReason } from './connectors/data/rpc'
import { deriveCards } from './connectors/derive'
import { isConnectedCard } from './connectors/redesign/taxonomy'
import type { HostedConnectorInput, LocalServerInput } from './connectors/types'

// Tab and sub-nav counts for the two capabilities whose lists are not one query (Skills and Tools
// count their own list queries). Each reads the same cache or store its page reads, so a count never
// fetches a second copy. A count is `value` once known; until then the caller reserves the slot, and
// when the agent's backend cannot answer it is `failed` (with a `retry`) instead of loading forever.

export interface CapabilityCount {
  value?: number
  failed: boolean
  retry: () => void
}

/** Connectors listed under Connected for this agent — derived from the same `deriveCards` +
 *  `isConnectedCard` predicate as the Connections page so badge and list never drift. `providerApps`:
 *  the page also lists model provider apps (ChatGPT), so a signed-in one counts. */
export function useConnectorsCount(scope: ProfileScope, enabled = true, providerApps = false): CapabilityCount {
  const list = useConnectorsListQuery(scope, enabled)
  const providers = useProviderApps(scope, enabled && providerApps)
  const config = useHermesConfigRecord(scope ?? undefined, enabled)
  const pluginServers = usePluginServers(scope, enabled)

  const retry = () => {
    void list.refetch()
    void config.refetch()
    providers.refetch()
  }

  // Signed out is an answer, not a failed read: the count is then the local connections alone.
  const signedOut = list.isError && isConnectorReason(list.error, 'NEEDS_NOUS_AUTH')

  if ((!list.data && list.isError && !signedOut) || (!config.data && config.isError) || providers.failed) {
    return { failed: true, retry }
  }

  if (!config.data || (!list.data && list.failureCount === 0) || providers.pending) {
    return { failed: false, retry }
  }

  const hosted: HostedConnectorInput[] =
    signedOut || !list.data || list.data.available === false
      ? []
      : list.data.connectors.map((row, index) => ({
          connected: row.connected,
          enabled: row.enabled !== false,
          slug: row.connector || `hosted-${index}`
        }))

  const rawServers = getServers(config.data)
  const localStatus: Record<string, 'ok' | 'off'> = {}

  for (const [name, entry] of Object.entries(rawServers)) {
    localStatus[name] = serverEnabled(entry) ? 'ok' : 'off'
  }

  const configServers: LocalServerInput[] = joinLocalServers({
    servers: rawServers,
    status: localStatus
  })

  const cards = [...deriveCards({ hosted, local: [...configServers, ...pluginServers] }), ...providers.cards]

  return { value: cards.filter(isConnectedCard).length, failed: false, retry }
}

/** Platforms this agent has set up — the Messaging tab's count (how many are usable). */
export function useMessagingCount(scope: ProfileScope, enabled = true): CapabilityCount {
  const platformsTick = useStore($platformsChangeTick)
  const scopeKey = profileScopeKey(scope)
  const scopeRef = useRef(scope)
  scopeRef.current = scope
  const [value, setValue] = useState<number | undefined>(undefined)
  const [failed, setFailed] = useState(false)
  const [tick, setTick] = useState(0)
  const retry = useCallback(() => setTick(current => current + 1), [])
  const [prevKey, setPrevKey] = useState(scopeKey)

  // A new scope is a new backend: no count from the previous one may stand in for it.
  if (prevKey !== scopeKey) {
    setPrevKey(scopeKey)
    setValue(undefined)
    setFailed(false)
  }

  useEffect(() => {
    if (!enabled) {
      return
    }

    let cancelled = false

    try {
      getMessagingPlatforms(scopeRef.current)
        .then(result => {
          if (!cancelled) {
            setValue(result.platforms.filter(platformInUse).length)
            setFailed(false)
          }
        })
        .catch(() => {
          if (!cancelled) {
            setFailed(true)
          }
        })
    } catch {
      // A window without the desktop bridge (tests, a shell without messaging) has no count.
      setFailed(true)
    }

    return () => {
      cancelled = true
    }
  }, [enabled, platformsTick, scopeKey, tick])

  return { failed, retry, value }
}

const profileName = (scope: ProfileScope): null | string =>
  !scope ? null : typeof scope === 'string' ? scope : (scope.profile ?? null)

/** Plugins turned on for this agent, counted over the rows its Plugins page lists: the
 *  installed agent plugins (bundled providers, platforms and the like are enabled by
 *  default and listed nowhere, so they never count) plus, on the agent's own page, every
 *  app-wide desktop plugin that page lists in its "Runs in the app" section. The plugin
 *  list is one owner-scoped store the Plugins page also loads; concurrent loads for the
 *  same owner share one request. `reachable` is false where this window's request does not
 *  reach the scope's backend (another machine, outside that agent's own settings): there
 *  is no count to read, so nothing is loaded. */
export function usePluginsCount(scope: ProfileScope, reachable = true): CapabilityCount {
  const request = useSettingsGatewayRequest()
  const owner = useSettingsOwner()
  const gatewayState = useStore($gatewayState)
  const rows = useStore($agentPlugins)
  const desktopRecords = useStore($pluginRecords)
  const ownerKey = useStore($agentPluginsOwnerKey)
  const loadedProfile = useStore($agentPluginsProfile)
  const status = useStore($agentPluginsStatus)
  const profile = profileName(scope)
  const owned = reachable && status === 'ready' && ownerKey === request.ownerKey && loadedProfile === profile
  // The load this count last asked for that failed; cleared by a retry or an owner change.
  const attempt = JSON.stringify([request.ownerKey ?? '', profile])
  const [failedAttempt, setFailedAttempt] = useState<null | string>(null)
  const failed = !owned && failedAttempt === attempt

  const load = useCallback(() => {
    setFailedAttempt(null)
    void loadAgentPlugins(request, profile).then(loaded => {
      if (loaded === false) {
        setFailedAttempt(attempt)
      }
    })
  }, [attempt, profile, request])

  useEffect(() => {
    if (reachable && gatewayState === 'open' && !owned && failedAttempt !== attempt) {
      load()
    }
    // A failure is settled until the person retries; it is not re-asked on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [attempt, gatewayState, owned, reachable])

  // Only an agent's own page lists the app-wide desktop rows; the inventory
  // badge keeps counting the agent rows alone, as it always has.
  const desktopPluginsOn = owner
    ? Object.values(desktopRecords).filter(record => record.status !== 'disabled').length
    : 0

  return {
    value: owned
      ? rows.filter(row => isDesktopRelevantPlugin(row) && row.status === 'enabled').length + desktopPluginsOn
      : undefined,
    failed,
    retry: load
  }
}
