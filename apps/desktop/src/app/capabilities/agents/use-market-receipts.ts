import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useEffect } from 'react'

import { $apiRequestScope, reachesOtherMachine } from '@/api/client'
import { type CatalogProfile, getCatalogProfiles } from '@/api/profiles'
import { agentMachine, agentPageHref } from '@/app/agent-settings/landing'
import { useI18n } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { readKey, writeKey } from '@/lib/storage'
import { hydrateAgentStarters, startersWriteRevision } from '@/store/agent-starters'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $notifications, notify } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import { $connection } from '@/store/session'

import type { CapabilityCount } from '../capability-counts'
import { type CapabilityScope, profileScopeConnectionId } from '../scope-selector'

import { useMarketCopy } from './market-copy'

/** The subtitle, receipts and install must agree even when a local pin overrides a remote primary. */
export function useMarketTarget(scope: CapabilityScope) {
  const { t } = useI18n()
  const registry = useStore($connectionsRegistry)
  const ambient = useStore($apiRequestScope)
  const active = useStore($connection)
  const connectionId = profileScopeConnectionId(scope.profile) ?? ambient.connectionId ?? active?.connectionId ?? null
  const profile = typeof scope.profile === 'string' ? scope.profile : scope.profile?.profile
  const machineId = agentMachine(connectionId)
  const registered = registry?.connections.find(row => row.id === machineId)
  const label = registered?.label
  const browser = isBrowserHostedDesktop()
  // Webapp's 'local' is its serving gateway. A native unregistered remote, on
  // the other hand, cannot be reached by pinning 'local' in the registry.
  const pinned = connectionId ?? (browser || active?.mode === 'local' ? 'local' : null)
  const browsing = profile ?? ambient.profile ?? (active?.connectionId === pinned ? active?.profile : undefined)
  const remote = targetIsRemote()
  const setupRoute =
    !scope.resolving && pinned && browsing && remote !== undefined
      ? { connectionId: pinned, profile: browsing, remote }
      : null
  const remoteName = targetLabel()

  function targetIsRemote() {
    if (browser && pinned === 'local') {
      return true
    }
    if (registered) {
      return registered.kind !== 'local'
    }
    if (pinned === 'local') {
      return false
    }
    return pinned && active?.connectionId === pinned ? reachesOtherMachine(active) : undefined
  }

  function targetLabel() {
    if (machineId !== 'local') {
      return label || machineId
    }
    if (browser) {
      return window.location.host
    }
    return !connectionId && active?.mode === 'remote' ? active.remoteHost || t.settings.connections.kindRemote : null
  }

  return {
    owner: { connectionId: pinned, profile },
    setupRoute,
    machineId,
    remoteName,
    machine: remoteName ?? label ?? t.commandCenter.thisDevice
  }
}

/** Only receipts are needed outside the gallery. Share the query client's freshness window so a
 *  lazy tab mounting after the badge resolved doesn't issue the same request again. */
export function useMarketReceipts(scope: CapabilityScope, enabled = true) {
  const target = useMarketTarget(scope)
  const queryKey = ['market-agents', target.owner.connectionId, scope.key]
  const receipts = useQuery({
    queryKey,
    enabled: enabled && !scope.resolving,
    networkMode: 'always',
    retry: false,
    // A failed badge read is the gallery's error too. Retry from its explicit action, not on mount.
    retryOnMount: false,
    queryFn: async () => {
      const sinceRevision = startersWriteRevision()
      const data = await getCatalogProfiles(target.owner)
      hydrateAgentStarters(target.owner.connectionId, data?.installed, { sinceRevision })
      return data
    }
  })

  useRecallNotices(target.owner.connectionId, receipts.data?.installed)
  return { ...target, queryKey, receipts }
}

/** Say it once per removed copy: dismissing the notice settles it until the reason changes. */
function useRecallNotices(connectionId: string | null, installed: readonly CatalogProfile[] | undefined) {
  const copy = useMarketCopy()
  const { t } = useI18n()
  const settings = t.settings.pluginPages.agentSettings
  useEffect(() => {
    for (const { name, display_name, recalled, recalled_paused } of installed ?? []) {
      const id = `market-recall:${JSON.stringify([connectionId, name])}`
      const key = `hermes.desktop.${id}`
      if (recalled && readKey(key) !== recalled && !$notifications.get().some(note => note.id === id)) {
        notify({
          id,
          kind: 'warning',
          title: copy.recalled(display_name || name),
          message: recalled,
          meta: recalled_paused ? copy.recalledPaused : copy.recalledKept,
          action: {
            label: settings,
            onClick: () => requestRoute(agentPageHref({ connectionId, profile: name }))
          },
          persistent: true,
          onDismiss: () => writeKey(key, recalled)
        })
      }
    }
  }, [connectionId, copy, installed, settings])
}

export function useMarketAgentCount(scope: CapabilityScope, enabled: boolean): CapabilityCount {
  const { receipts } = useMarketReceipts(scope, enabled)
  const installed = receipts.data?.installed
  // A recipe can have several copies. Older backends return receipts without the listing.
  const entries = receipts.data?.entries
  const listed = entries && new Set(entries.map(row => row.name))
  const ids = new Set(installed?.filter(row => !listed || listed.has(row.id) || row.recalled).map(row => row.id))

  return {
    value: installed && !scope.resolving ? ids.size : undefined,
    failed: receipts.isError,
    retry: () => void receipts.refetch()
  }
}
