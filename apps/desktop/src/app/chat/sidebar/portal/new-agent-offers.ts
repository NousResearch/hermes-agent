import { useStore } from '@nanostores/react'

import type { AgentSettingsOwner } from '@/app/agent-settings/data'
import { agentMachine } from '@/app/agent-settings/landing'
import { useI18n } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $profiles } from '@/store/profile'
import { $gatewayState } from '@/store/session'

import type { useSimplifiedAgents } from '../use-simplified-agents'

export type MachineState = 'open' | 'connecting' | 'idle' | 'closed' | 'error'

interface RosterSourceReach {
  connectionId: null | string
  error?: string
  kind?: string
  needsSignIn?: boolean
  reachable?: boolean
}

/** A machine's state as the app knows it: the gateway's own for the window's machine, the roster's
 *  reach for another. A sleeping Hermes Cloud machine is available like any reachable one: the
 *  roster only stops BACKGROUND contact with it (it is not asked, so it is not woken), and opening
 *  it or sending to it wakes it. Auto-saved and adopted rows read alike (the roster publishes both by
 *  the machine link, `rosterSourceKind`). */
export function machineState(
  connectionId: null | string,
  selected: boolean,
  gatewayState: MachineState,
  roster: null | { sources: readonly RosterSourceReach[] },
  cloud = false
): MachineState {
  const machineKey = machineOrderKey(connectionId)
  const source = roster?.sources.find(source => machineOrderKey(source.connectionId) === machineKey)

  // The window's Cloud machine (*cloud*: its saved row carries the machine link) that is not dialing
  // is asleep or parked on its Sign in again prompt: waiting on the user, not down or loading. It
  // reads available from the saved row at once, before any roster (whose machine-linked refusal also
  // reads reachable, `rosterSourceStatus`), and the user's click or Reconnect retries.
  const waitingCloud = cloud || Boolean(source?.needsSignIn && source.reachable)

  if (selected && waitingCloud && gatewayState !== 'open' && gatewayState !== 'connecting') {
    return 'open'
  }

  return selected ? gatewayState : source ? (source.reachable ? 'open' : 'closed') : 'idle'
}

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
  const machines = new Map<string, { connectionId: null | string; label: string }>()

  for (const agent of agents) {
    const key = machineOrderKey(agent.connectionId)
    const existing = machines.get(key)

    if (!existing) {
      machines.set(key, { connectionId: agent.connectionId, label: agent.gateway })
    } else if (existing.connectionId === null && agent.connectionId !== null) {
      existing.connectionId = agent.connectionId
      existing.label = agent.gateway
    }
  }

  const activeMachineKey = machineOrderKey(activeConnection ?? owner)
  const ownerMachineKey = machineOrderKey(owner)

  return [...machines].map(([machineKey, { connectionId, label }]) => {
    const selected = machineKey === activeMachineKey
    const saved = registry?.connections.find(row => row.id === connectionId)
    const state = machineState(connectionId, selected, gatewayState, roster, Boolean(saved?.cloudMachineId))
    const machine = { connectionId, label, selected, state }
    const waitingFor = (waiting: string) => ({ ...machine, tip: `${t.profiles.newProfile} · ${waiting}`, waiting })

    if (state !== 'open') {
      return waitingFor(status[state])
    }

    // An installed agent the machine serves, from the roster or (this window's machine) its own
    // profile list: a row listed only for its chats may be of a profile the machine no longer has,
    // and the dialog reads and creates through this one.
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
