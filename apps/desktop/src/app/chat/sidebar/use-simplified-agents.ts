import { useStore } from '@nanostores/react'
import { useCallback, useMemo } from 'react'

import { $apiRequestScope } from '@/api/client'
import type { DesktopConnectionKind } from '@/global'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $botMeta, $lastRoster, type BotMetaSnapshot } from '@/plugins/hermes-bots/data'
import { rosterActivityMs } from '@/plugins/hermes-bots/roster-pane-derivation'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $portalAgentOrderByMachine,
  $portalAgentOrderMode,
  $portalMachineOrder,
  type AgentOrderMode,
  compareAgentsByMode,
  compareMachineOrder,
  effectiveAgentOrderMode,
  machineOrderKey
} from '@/store/portal-agent-order'
import { $profiles, defaultAgentDisplayName } from '@/store/profile'
import { secondaryWindowOwnerRoute } from '@/store/windows'

import { agentRosterRow } from './agent-roster-row'
import { gatewayLabel } from './gateway-group-model'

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
  title?: string
}

/** The name an agent row shows. The title this window holds wins — an Edit
 *  Profile save writes it before (and, on older gateways, instead of) the
 *  backend copy, so the sidebar never waits on a profile-list round trip for a
 *  rename. Reconciliation replaces a stale local title with the backend's own
 *  on the next roster read, which is why its title and the roster's
 *  `profileMetadata.title` come next. Then the core display name, then the
 *  canonical name. */
function agentLabel(
  meta: BotMetaSnapshot,
  connectionId: null | string,
  profile: string,
  server: AgentNameSource = {}
): string {
  const key = connectionId ? `${connectionId}::${profile}` : profile
  const title = (meta[key]?.title || '').trim() || (server.title || '').trim()

  if (title) {
    return title
  }

  const display = (server.displayName || '').trim()

  return display || defaultAgentDisplayName(profile)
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
 *  two machines otherwise reads the same. Null (the plain profile label) on one machine, or for a
 *  chat whose agent the roster does not list. */
export function sessionAgentLabeler(agents: readonly SimplifiedAgent[], owner: string | null) {
  const byKey = new Map(agents.map(agent => [agentKey(agent), agent]))
  const machines = new Set(agents.map(agent => agent.gateway)).size

  return (row: SessionInfo): null | string => {
    const agent = machines > 1 ? byKey.get(sessionAgentKey(row, owner)) : undefined

    return agent ? `${defaultAgentDisplayName(row.profile || 'default')} · ${agent.gateway}` : null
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
function useMachineLabel(owner: string | null) {
  const { t } = useI18n()
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const localTitle = t.settings.gateway.webappHostTitle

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

/** Recency uses the classic pane clock, resolved per machine so a remote profile does not borrow a
 *  local row by name. Other modes leave the map empty. The sidebar session list is the wrong clock. */
function recencyByAgent(
  agents: readonly SimplifiedAgent[],
  mode: AgentOrderMode,
  rosterRows: RosterRow[],
  owner: null | string,
  metaAll: BotMetaSnapshot
): Map<string, number> {
  const activity = new Map<string, number>()

  if (mode !== 'recency') {
    return activity
  }

  for (const agent of agents) {
    activity.set(agentKey(agent), rosterActivityMs(agentRosterRow(agent, rosterRows, owner), metaAll))
  }

  return activity
}

function sortSimplifiedAgents(
  agents: Iterable<SimplifiedAgent>,
  mode: AgentOrderMode,
  machineOrder: readonly string[],
  agentOrderByMachine: Record<string, readonly string[] | undefined>,
  activity: ReadonlyMap<string, number>
): SimplifiedAgent[] {
  return [...agents].sort((a, b) => {
    const aMachine = machineOrderKey(a.connectionId)
    const bMachine = machineOrderKey(b.connectionId)
    const aKey = agentKey(a)
    const bKey = agentKey(b)

    return (
      compareMachineOrder(machineOrder, aMachine, bMachine, a.gateway, b.gateway) ||
      compareAgentsByMode(
        mode,
        agentOrderByMachine[aMachine],
        aKey,
        bKey,
        a.label,
        b.label,
        activity.get(aKey) ?? 0,
        activity.get(bKey) ?? 0
      ) ||
      a.id.localeCompare(b.id)
    )
  })
}

export function useSimplifiedAgents(sessions: SessionInfo[]) {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const metaAll = useStore($botMeta)
  const machineOrder = useStore($portalMachineOrder)
  const agentOrderByMachine = useStore($portalAgentOrderByMachine)
  const agentOrderMode = useStore($portalAgentOrderMode)
  const rosterRows = useStore($lastRoster)
  const owner = useSimplifiedOwner()
  const machineLabel = useMachineLabel(owner)

  // Rebuilt only when an input that can change the roster, its chats or its order moves: typing in
  // search re-renders the sidebar without re-bucketing every session into every agent.
  const pinnedConnectionId = secondaryWindowOwnerRoute()?.connectionId ?? null

  return useMemo(() => {
    const agents = new Map<string, SimplifiedAgent>()

    for (const agent of roster?.agents ?? []) {
      if (pinnedConnectionId && agent.connectionId !== pinnedConnectionId) {
        continue
      }

      const id = JSON.stringify([agent.connectionId, agent.profile])
      agents.set(id, {
        id,
        profile: agent.profile,
        label: agentLabel(metaAll, agent.connectionId, agent.profile, {
          displayName: agent.profileMetadata?.display_name,
          title: agent.profileMetadata?.title
        }),
        connectionId: agent.connectionId,
        gateway: machineLabel(agent.connectionId, agent.connectionLabel),
        connectionKind: agent.connectionKind,
        targetProfile: agent.targetProfile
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
      const id = JSON.stringify([profileOwner, profile.name])
      const existing = agents.get(id)
      agents.set(id, {
        id,
        profile: profile.name,
        label: agentLabel(metaAll, profileOwner, profile.name, {
          displayName: profile.display_name,
          title: profile.bot_title
        }),
        connectionKind:
          existing?.connectionKind ??
          roster?.sources.find(source => source.connectionId === profileOwner)?.kind ??
          registry?.connections.find(connection => connection.id === profileOwner)?.kind,
        targetProfile: existing?.targetProfile,
        connectionId: profileOwner,
        gateway: machineLabel(profileOwner)
      })
    }

    // Keyed by `agentKey`: read with `sessionsByAgent.get(agentKey(agent))`.
    const sessionsByAgent = new Map<string, SessionInfo[]>()
    const known = new Set([...agents.values()].map(agentKey))

    for (const session of sessions) {
      const sessionConnectionId = session.connection_id || profileOwner

      if (pinnedConnectionId && sessionConnectionId !== pinnedConnectionId) {
        continue
      }

      const key = sessionAgentKey(session, owner)
      const rows = sessionsByAgent.get(key) ?? []
      rows.push(session)
      sessionsByAgent.set(key, rows)

      // Keep chats reachable while the profile roster is loading or incomplete.
      if (!known.has(key)) {
        const connectionId = sessionConnectionId
        const profile = session.profile || 'default'
        const id = JSON.stringify([connectionId, profile])
        known.add(key)
        agents.set(id, {
          id,
          profile,
          label: agentLabel(metaAll, connectionId, profile),
          connectionId,
          gateway: machineLabel(connectionId)
        })
      }
    }

    const mode = effectiveAgentOrderMode(agentOrderMode, agentOrderByMachine)
    const list = [...agents.values()]
    const sorted = sortSimplifiedAgents(
      list,
      mode,
      machineOrder,
      agentOrderByMachine,
      recencyByAgent(list, mode, rosterRows, owner, metaAll)
    )

    return { agents: sorted, owner, sessionsByAgent }
  }, [
    agentOrderByMachine,
    agentOrderMode,
    machineLabel,
    machineOrder,
    metaAll,
    owner,
    pinnedConnectionId,
    profiles,
    registry,
    roster,
    rosterRows,
    sessions
  ])
}
