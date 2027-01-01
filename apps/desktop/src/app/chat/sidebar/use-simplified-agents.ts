import { useStore } from '@nanostores/react'
import { useCallback, useMemo } from 'react'

import { $apiRequestScope } from '@/api/client'
import type { DesktopConnectionKind, DesktopConnectionsRegistry, DesktopRosterAgent } from '@/global'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { useListKeeper, useObjectKeeper } from '@/lib/keep-identical'
import { connectionMachineName, qualifiedAgentLabel } from '@/lib/machine-label'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $botMeta, type BotMetaSnapshot } from '@/plugins/hermes-bots/data'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $portalAgentOrderByMachine,
  $portalMachineOrder,
  compareAgentOrder,
  compareMachineOrder,
  machineOrderKey
} from '@/store/portal-agent-order'
import { $profiles, defaultAgentDisplayName } from '@/store/profile'
import { secondaryWindowOwnerRoute } from '@/store/windows'

import { gatewayLabel, localMachineTitle } from './gateway-group-model'

export interface SimplifiedAgent {
  id: string
  profile: string
  label: string
  connectionId: string | null
  gateway: string
  connectionKind?: DesktopConnectionKind
  targetProfile?: string
}

/** The backend-reported identity a row may carry: its Bot Mode title and core
 *  profile display name. Both are presentation-only; `profile` stays the id. */
interface AgentNameSource {
  displayName?: string
  /** The title is the fleet roster's copy, which is read less often than Bot Mode's own. */
  rosterCopy?: boolean
  title?: string
}

/** The name an agent row shows. The title this window holds wins — an Edit
 *  Profile save writes it before (and, on older gateways, instead of) the
 *  backend copy, so the sidebar never waits on a profile-list round trip for a
 *  rename. Reconciliation replaces a stale local title with the backend's own
 *  on the next roster read, which is why its title and the roster's
 *  `profileMetadata.title` come next. Then the core display name, then the
 *  canonical name. Ignore only the specific name that was cleared. */
export function agentLabel(
  meta: BotMetaSnapshot,
  connectionId: null | string,
  profile: string,
  server: AgentNameSource = {},
  machineName?: null | string
): string {
  const key = connectionId ? `${connectionId}::${profile}` : profile
  const held = meta[key]
  const reported = (server.title || '').trim()
  const title =
    (held?.title || '').trim() || (server.rosterCopy && held?.localClearedTitle === reported ? '' : reported)

  if (title) {
    return title
  }

  const display = (server.displayName || '').trim()

  return display || defaultAgentDisplayName(profile, machineName)
}

/** The backend owner an agent stands for: its machine and the profile that machine serves (a
 *  roster agent may be listed under another name). */
export function agentOwner(
  agent: Pick<SimplifiedAgent, 'connectionId' | 'profile' | 'targetProfile'>
): AgentSidebarOwner {
  return { connectionId: agent.connectionId, profile: agent.targetProfile || agent.profile }
}

/** The one key everything per agent shares: its chats, hide, disclosure, order, Show all, attention. */
export function agentKey(agent: Pick<SimplifiedAgent, 'connectionId' | 'profile' | 'targetProfile'>): string {
  return agentSidebarKey(agentOwner(agent))
}

/** Stable listed-row identity: normalizes only the machine ID (`null` and `'local'` share
 *  `'local'`) while preserving `agent.profile`, so sibling rows targeting the same backend
 *  profile (such as an alias row `research -> default` beside `default`) keep distinct keys. */
export function agentRowKey(agent: Pick<SimplifiedAgent, 'connectionId' | 'profile'>): string {
  return JSON.stringify([machineOrderKey(agent.connectionId), agent.profile])
}

/** The key of the agent a chat belongs to. A row names the profile its backend serves; a row with no
 *  machine is the serving owner's. */
export function sessionAgentKey(row: SessionInfo, owner: string | null): string {
  return agentSidebarKey({ connectionId: row.connection_id || owner, profile: row.profile || 'default' })
}

/** A pinned chat's profile label with its agent's machine, the `name · machine` form the agent
 *  menus and the New chat picker use, once the agents span several machines: the same profile on
 *  two machines otherwise reads the same. On one machine it is the agent's own name. Null (the plain
 *  profile label) for a chat whose agent the roster does not list. */
export function sessionAgentLabeler(agents: readonly SimplifiedAgent[], owner: string | null) {
  const byKey = new Map(agents.map(agent => [agentKey(agent), agent]))
  const machines = new Set(agents.map(agent => agent.gateway)).size

  return (row: SessionInfo): null | string => {
    const agent = byKey.get(sessionAgentKey(row, owner))

    if (!agent) {
      return null
    }

    return machines > 1 ? qualifiedAgentLabel(agent.label, agent.gateway) : agent.label
  }
}

export function useSimplifiedOwner() {
  const registry = useStore($connectionsRegistry)
  const roster = useStore($fleetRoster)
  const activeConnection = useStore($activeConnectionId)
  const apiScope = useStore($apiRequestScope)
  const pinnedConnectionId = secondaryWindowOwnerRoute()?.connectionId ?? null

  return pinnedConnectionId ?? apiScope.connectionId ?? activeConnection ?? roster?.primaryConnectionId ?? registry?.primary ?? null
}

/** One display label per machine for every consumer (sidebar, picker, conversation header): the
 *  registry name, else the roster's label, except that a roster label which is just the serving
 *  host's address reads as the local host title. Settling here keeps labels stable while the roster
 *  loads instead of flipping from the host title to a raw address. */
export function useMachineLabel(owner: string | null) {
  const { t } = useI18n()
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const localTitle = localMachineTitle(t)

  // A stable identity so the agent roster's memo key below only changes when a label could.
  return useCallback(
    (connectionId: string | null, rosterLabel?: string) => {
      const registered = registry?.connections.find(connection => connection.id === connectionId)

      if (registered?.label) {
        return registered.label
      }

      const label = rosterLabel ?? roster?.sources.find(source => source.connectionId === connectionId)?.label

      if (!label) {
        return gatewayLabel(connectionId ?? 'local', registry, localTitle)
      }

      const address =
        registered?.url && URL.canParse(registered.url)
          ? new URL(registered.url).host
          : registered?.host || (connectionId === owner && isBrowserHostedDesktop() ? window.location.host : '')

      return label === address ? localTitle : label
    },
    [localTitle, owner, registry, roster]
  )
}

/** Whether a machine is still saved. A roster refresh can lag a removal or fail; only the registry
 *  tells a removed machine from an unreachable one. Before the registry loads, every machine counts. */
export function savedConnectionFilter(registry: DesktopConnectionsRegistry | null) {
  const saved = registry && new Set(registry.connections.map(connection => connection.id))

  return (id: null | string | undefined) => !saved || !id || id === 'local' || saved.has(id)
}

/** The machines the sidebar gives a section: the saved ones, or in a second window its own machine
 *  alone (that window's Pinned chats still span machines, so rows use `savedConnectionFilter`). */
export function sidebarConnectionFilter(registry: DesktopConnectionsRegistry | null) {
  const pinned = secondaryWindowOwnerRoute()?.connectionId

  return pinned ? (id: null | string | undefined) => id === pinned : savedConnectionFilter(registry)
}

/** A pinned SSH machine has one listed route (default -> remoteProfile), even
 *  when the gateway inventory lists its siblings. Map each input onto that route
 *  without treating ordinary aliases on unpinned machines as duplicates. */
function sidebarProfileRoutes(registry: DesktopConnectionsRegistry | null) {
  const pins = new Map<string, string>()
  for (const { id, kind, remoteProfile } of registry?.connections ?? []) {
    if (kind === 'ssh' && remoteProfile) {
      pins.set(id, remoteProfile)
    }
  }

  return {
    // Only the fleet roster uses the default alias. A default chat in the gateway
    // inventory is a different profile, not a chat to reassign to the pin.
    roster(agent: DesktopRosterAgent) {
      const pin = pins.get(agent.connectionId)
      return {
        profile: pin ? 'default' : agent.profile,
        labelProfile: pin || agent.profile,
        targetProfile: pin || agent.targetProfile
      }
    },
    served(connectionId: null | string, name: string) {
      const pin = connectionId && pins.get(connectionId)
      if (!pin) {
        return { profile: name, targetProfile: undefined }
      }

      return name === pin ? { profile: 'default', targetProfile: pin } : null
    }
  }
}

export function useSimplifiedAgents(sessions: SessionInfo[]) {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const metaAll = useStore($botMeta)
  const machineOrder = useStore($portalMachineOrder)
  const agentOrderByMachine = useStore($portalAgentOrderByMachine)
  const owner = useSimplifiedOwner()
  const machineLabel = useMachineLabel(owner)
  const keepAgents = useObjectKeeper<SimplifiedAgent>()
  const keepChats = useListKeeper<SessionInfo>()

  // Rebuilt only when an input that can change the roster, its chats or its order moves: typing in
  // search re-renders the sidebar without re-bucketing every session into every agent.
  const { agentsById, sessionsByAgent } = useMemo(() => {
    const allowed = sidebarConnectionFilter(registry)
    const routes = sidebarProfileRoutes(registry)
    const agents = new Map<string, SimplifiedAgent>()
    // The machine's own name only, without the localized generic title the label fallback shows:
    // an untitled default agent must read as Hermes on a machine with no real name yet.
    const machineName = (connectionId: null | string, rosterLabel?: string) =>
      connectionMachineName({
        browserHost: isBrowserHostedDesktop() ? window.location.host : '',
        connectionId,
        connections: registry?.connections,
        fallbackLabel: rosterLabel,
        isActiveConnection: connectionId === owner,
        sources: roster?.sources
      })

    for (const agent of roster?.agents ?? []) {
      if (!allowed(agent.connectionId)) {
        continue
      }

      const route = routes.roster(agent)
      const id = JSON.stringify([agent.connectionId, route.profile])
      const gateway = machineLabel(agent.connectionId, agent.connectionLabel)
      agents.set(id, {
        id,
        profile: route.profile,
        label: agentLabel(
          metaAll,
          agent.connectionId,
          route.labelProfile,
          {
            displayName: agent.profileMetadata?.display_name,
            rosterCopy: true,
            title: agent.profileMetadata?.title
          },
          machineName(agent.connectionId, agent.connectionLabel)
        ),
        connectionId: agent.connectionId,
        gateway,
        connectionKind: agent.connectionKind,
        targetProfile: route.targetProfile
      })
    }

    // If the roster or registry already identifies the local machine as `'local'`, keep profiles
    // owned by a not-yet-settled `null` owner under `'local'` so `[null, p]` never splits from
    // `['local', p]` into a duplicate "This device" group.
    const hasLocalSource =
      roster?.agents.some(agent => agent.connectionId === 'local') ||
      roster?.sources.some(source => source.connectionId === 'local') ||
      registry?.connections.some(connection => connection.id === 'local')
    const profileOwner = owner ?? (hasLocalSource ? 'local' : null)

    for (const profile of profiles) {
      const route = routes.served(profileOwner, profile.name)
      if (!route) {
        continue
      }

      const id = JSON.stringify([profileOwner, route.profile])
      const existing = agents.get(id)
      const gateway = machineLabel(profileOwner)
      agents.set(id, {
        id,
        profile: route.profile,
        label: agentLabel(
          metaAll,
          profileOwner,
          profile.name,
          {
            displayName: profile.display_name,
            title: profile.bot_title
          },
          machineName(profileOwner)
        ),
        connectionKind:
          existing?.connectionKind ??
          roster?.sources.find(source => source.connectionId === profileOwner)?.kind ??
          registry?.connections.find(connection => connection.id === profileOwner)?.kind,
        targetProfile: route.targetProfile ?? existing?.targetProfile,
        connectionId: profileOwner,
        gateway
      })
    }

    // Keyed by `agentKey`: read with `sessionsByAgent.get(agentKey(agent))`.
    const sessionsByAgent = new Map<string, SessionInfo[]>()
    const known = new Set([...agents.values()].map(agentKey))

    for (const session of sessions) {
      const sessionConnectionId = session.connection_id || profileOwner

      const name = session.profile || 'default'
      const route = routes.served(sessionConnectionId, name)
      if (!allowed(sessionConnectionId) || !route) {
        continue
      }

      const key = sessionAgentKey(session, owner)
      const rows = sessionsByAgent.get(key) ?? []
      rows.push(session)
      sessionsByAgent.set(key, rows)

      // Keep chats reachable while the profile roster is loading or incomplete.
      if (!known.has(key)) {
        const connectionId = sessionConnectionId
        const { profile, targetProfile } = route
        const id = JSON.stringify([connectionId, profile])
        const gateway = machineLabel(connectionId)
        known.add(key)
        agents.set(id, {
          id,
          profile,
          label: agentLabel(metaAll, connectionId, name, {}, machineName(connectionId)),
          targetProfile,
          connectionId,
          gateway
        })
      }
    }

    const sorted = [...agents.values()].sort((a, b) => {
      const aMachine = machineOrderKey(a.connectionId)
      const bMachine = machineOrderKey(b.connectionId)

      return (
        compareMachineOrder(machineOrder, aMachine, bMachine, a.gateway, b.gateway) ||
        compareAgentOrder(agentOrderByMachine[aMachine], agentKey(a), agentKey(b), a.label, b.label) ||
        a.id.localeCompare(b.id)
      )
    })

    // An agent nothing happened to keeps its objects, so its card need not draw again.
    return {
      agentsById: keepAgents(new Map(sorted.map(agent => [agent.id, agent]))),
      sessionsByAgent: keepChats(sessionsByAgent)
    }
  }, [
    agentOrderByMachine,
    keepAgents,
    keepChats,
    machineLabel,
    machineOrder,
    metaAll,
    owner,
    profiles,
    registry,
    roster,
    sessions
  ])
  const agents = useMemo(() => [...agentsById.values()], [agentsById])

  return useMemo(() => ({ agents, owner, sessionsByAgent }), [agents, owner, sessionsByAgent])
}
