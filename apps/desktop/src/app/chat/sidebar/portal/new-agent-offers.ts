import { isAgentToolsOnlyConnection } from '@hermes/shared'
import { useStore } from '@nanostores/react'

import type { AgentSettingsOwner } from '@/app/agent-settings/data'
import { agentMachine } from '@/app/agent-settings/landing'
import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import { useI18n } from '@/i18n'
import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $connectionSockets } from '@/store/connection-sockets'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { machineRowFacts, machineState, type MachineState } from '@/store/machine-status'
import { $portalMachineOrder, compareMachineOrder, machineOrderKey } from '@/store/portal-agent-order'
import { $profiles } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import { secondaryWindowOwnerRoute } from '@/store/windows'

import type { SimplifiedAgent, useSimplifiedAgents } from '../use-simplified-agents'

export function useMachineStatusText(): Record<MachineState, string> {
  const { t } = useI18n()

  return {
    open: t.shell.gatewayMenu.connected,
    connecting: t.shell.gatewayMenu.connecting,
    idle: t.common.loading,
    closed: t.shell.gatewayMenu.offline,
    error: t.shell.gatewayMenu.offline
  }
}

interface Machine {
  connectionId: null | string
  label: string
  /** The window's own machine. */
  selected: boolean
  state: MachineState
  /** New agent's tip: its name, and what it waits for while this machine cannot take one. */
  tip: string
}

/** A listed machine and where New agent stands for it: the owner to open the dialog for, or what
 *  it waits for. */
export type NewAgentOffer = Machine &
  ({ owner: AgentSettingsOwner; waiting?: never } | { owner?: never; waiting: string })

interface ListedMachine {
  connectionId: null | string
  label: string
}

/** Which gateway each saved connection reaches. The roster is the live view and wins over the
 *  install id the registry recorded. */
function installIdsOf(
  roster: DesktopAgentRoster | null,
  registry: DesktopConnectionsRegistry | null
): Map<string, string> {
  const installIds = new Map<string, string>()

  for (const connection of registry?.connections ?? []) {
    if (connection.installId) {
      installIds.set(connection.id, connection.installId)
    }
  }

  for (const source of roster?.sources ?? []) {
    if (source.installId) {
      installIds.set(source.connectionId, source.installId)
    }
  }

  return installIds
}

function addRosterMachines(
  machines: Map<string, ListedMachine>,
  sources: DesktopAgentRoster['sources'],
  pinnedMachineKey: null | string,
  shownInstallIds: Set<string>,
  installIds: ReadonlyMap<string, string>,
  toolOnlyIds: ReadonlySet<string>
) {
  for (const source of sources) {
    if (toolOnlyIds.has(source.connectionId)) {
      continue
    }

    if (pinnedMachineKey && machineOrderKey(source.connectionId) !== pinnedMachineKey) {
      continue
    }

    const key = machineOrderKey(source.connectionId)
    const installId = installIds.get(source.connectionId) ?? source.installId

    if (installId && shownInstallIds.has(installId)) {
      continue
    }

    if (installId) {
      shownInstallIds.add(installId)
    }

    if (!machines.has(key)) {
      machines.set(key, { connectionId: source.connectionId, label: source.label })
    }
  }
}

function addRegistryMachines(
  machines: Map<string, ListedMachine>,
  connections: DesktopConnectionsRegistry['connections'],
  pinnedMachineKey: null | string,
  shownInstallIds: Set<string>,
  installIds: ReadonlyMap<string, string>,
  toolOnlyIds: ReadonlySet<string>
) {
  for (const connection of connections) {
    if (toolOnlyIds.has(connection.id)) {
      continue
    }

    if (pinnedMachineKey && machineOrderKey(connection.id) !== pinnedMachineKey) {
      continue
    }

    const key = machineOrderKey(connection.id)
    const installId = installIds.get(connection.id) ?? connection.installId

    if (installId && shownInstallIds.has(installId)) {
      continue
    }

    if (installId) {
      shownInstallIds.add(installId)
    }

    if (machines.has(key)) {
      continue
    }

    machines.set(key, { connectionId: connection.id, label: connection.label })
  }
}

/** Every machine the sidebar lists: its agents' machines, then saved sources and registry rows
 *  with no roster agent (an unreachable remote whose profile list came back empty). One backend
 *  saved under two addresses shares an install_id, so only its first row is kept — the fleet rail's
 *  rule. A secondary window pinned to one connection lists that machine alone. */
function collectListedMachines(
  agents: SimplifiedAgent[],
  roster: DesktopAgentRoster | null,
  registry: DesktopConnectionsRegistry | null
): Map<string, ListedMachine> {
  const installIds = installIdsOf(roster, registry)
  const toolOnlyIds = new Set(
    (registry?.connections ?? []).filter(isAgentToolsOnlyConnection).map(connection => connection.id)
  )
  const machines = new Map<string, ListedMachine>()
  const shownInstallIds = new Set<string>()

  for (const agent of agents) {
    if (agent.connectionId && toolOnlyIds.has(agent.connectionId)) {
      continue
    }

    const key = machineOrderKey(agent.connectionId)
    const existing = machines.get(key)
    const installId = installIds.get(agent.connectionId ?? key)

    if (!existing) {
      machines.set(key, { connectionId: agent.connectionId, label: agent.gateway })
    } else if (existing.connectionId === null && agent.connectionId !== null) {
      existing.connectionId = agent.connectionId
      existing.label = agent.gateway
    }

    if (installId) {
      shownInstallIds.add(installId)
    }
  }

  const pinnedConnectionId = secondaryWindowOwnerRoute()?.connectionId
  const pinnedMachineKey = pinnedConnectionId ? machineOrderKey(pinnedConnectionId) : null

  addRosterMachines(machines, roster?.sources ?? [], pinnedMachineKey, shownInstallIds, installIds, toolOnlyIds)
  addRegistryMachines(machines, registry?.connections ?? [], pinnedMachineKey, shownInstallIds, installIds, toolOnlyIds)

  return machines
}

/** New agent for every machine the sidebar lists, in the list's order. A machine's row and the
 *  Agents header both read this, so they cannot say different things about the same machine. */
export function useNewAgentOffers({ agents, owner }: ReturnType<typeof useSimplifiedAgents>): NewAgentOffer[] {
  const { t } = useI18n()
  const status = useMachineStatusText()
  const roster = useStore($fleetRoster)
  const profiles = useStore($profiles)
  const activeConnection = useStore($activeConnectionId)
  const gatewayState = useStore($gatewayState)
  const registry = useStore($connectionsRegistry)
  const failures = useStore($cloudDialFailures)
  const sockets = useStore($connectionSockets)
  const machineOrder = useStore($portalMachineOrder)
  const machines = collectListedMachines(agents, roster, registry)

  const activeMachineKey = machineOrderKey(activeConnection ?? owner)
  const ownerMachineKey = machineOrderKey(owner)

  return [...machines]
    .sort(([aKey, a], [bKey, b]) => compareMachineOrder(machineOrder, aKey, bKey, a.label, b.label))
    .map(([machineKey, { connectionId, label }]) => {
      const selected = machineKey === activeMachineKey
      const state = machineState(
        connectionId,
        selected,
        gatewayState,
        roster,
        machineRowFacts(connectionId, registry, failures, sockets)
      )
      const machine = { connectionId, label, selected, state }
      const waitingFor = (waiting: string) => ({ ...machine, tip: `${t.profiles.newProfile} · ${waiting}`, waiting })

      if (state !== 'open') {
        return waitingFor(status[state])
      }

      // An installed agent the machine serves, from the roster or (this window's machine) its own
      // profile list: a row listed only for its chats may be of a profile the machine no longer
      // has, and the dialog reads and creates through this one.
      const rostered = roster?.agents.find(
        agent => machineOrderKey(agent.connectionId) === machineKey && agent.reachable !== false
      )
      const profile = rostered
        ? rostered.targetProfile || rostered.profile
        : machineKey === ownerMachineKey
          ? profiles[0]?.name
          : undefined

      return profile
        ? { ...machine, owner: { connectionId: agentMachine(connectionId), profile }, tip: t.profiles.newProfile }
        : waitingFor(t.common.loading)
    })
}
