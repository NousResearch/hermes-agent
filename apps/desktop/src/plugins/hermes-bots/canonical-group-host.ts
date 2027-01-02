import { useGatewayActivationEpoch } from '@hermes/plugin-sdk'
import { useEffect, useState } from 'react'

import {
  botOnConnection,
  connectionName,
  type GroupCapabilityState,
  groupCreationEngine,
  type GroupCreationPlan,
  groupCreationSource,
  groupExecutionMode
} from './canonical-group-capabilities'
import {
  peerRoute,
  peerTargetKey,
  type PeerTargetState,
  readPeerTargets,
  savedMachineTargets,
  seatsSavedMachines
} from './canonical-group-peers'
import { canonicalGroupRequest, type CanonicalGroupRoute } from './canonical-groups'
import type { RosterRow } from './types'

/** Which machine's gateway runs a new group chat. The gateway that runs it must reach every other
 *  member's machine by itself, so Desktop asks the candidates in order and takes the first that can:
 *  the window's connection, This device, then the other machines the picked Bots run on. */
export interface GroupHostPlan extends GroupCreationPlan {
  /** Where the group chat is created (absent while no machine can run it). */
  host?: CanonicalGroupRoute
  /** The Bots as that machine sees them, and how each one on another machine joins. */
  selection?: RosterRow[]
  targets?: ReadonlyMap<string, PeerTargetState>
}

/** One machine that never answers must not hold up asking the next. */
const HOST_DEADLINE_MS = 20_000
/** Asking for a Hermes Cloud machine wakes it, and a sleeping one takes this long to start. */
const CLOUD_DEADLINE_MS = 100_000
const LOCAL = 'local'
const NO_TARGETS: ReadonlyMap<string, PeerTargetState> = new Map()

export const canCreateGroup = (plan: GroupCreationPlan) => plan.engine === 'gateway' || plan.engine === 'gateway-peer'

function withDeadline<T>(work: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error('unreachable')), ms)
  })

  return Promise.race([work, deadline]).finally(() => clearTimeout(timer))
}

const machineOf = (bot: RosterRow, active: string) => String(bot.connectionId || bot.route?.connectionId || active)

/** The window's own Bots carry no route; another machine's gateway needs one to seat them. "This
 *  device" would name the wrong computer in a group chat saved on another one. */
function seenFrom(bot: RosterRow, host: string, active: string): RosterRow {
  const connectionId = machineOf(bot, active)

  if (connectionId === host) {
    return bot
  }

  return {
    ...bot,
    ...(host === active ? {} : { connectionId, sourceScoped: true }),
    connectionLabel: connectionId === LOCAL && bot.connectionLabel === 'This device' ? undefined : bot.connectionLabel
  }
}

/** The profile a machine's group chats are created under: its default Bot's when it was picked. */
function hostRoute(connectionId: string, selection: RosterRow[], active: CanonicalGroupRoute): CanonicalGroupRoute {
  if (connectionId === active.connectionId) {
    return active
  }
  const profiles = selection
    .filter(bot => machineOf(bot, active.connectionId) === connectionId)
    .map(bot => bot.route?.targetProfile ?? bot.targetProfile ?? bot.name)

  return { connectionId, profile: profiles.length && !profiles.includes('default') ? profiles[0] : 'default' }
}

/** How each Bot on another machine joins a group chat on `host`: over the machine `host` has saved,
 *  else by the address its own gateway advertises (an older Hermes on either side). */
async function hostTargets(host: CanonicalGroupRoute, snapshot: unknown, selection: RosterRow[]) {
  const targets = new Map(await savedMachineTargets(host, snapshot, selection))
  const rest = selection.filter(bot => {
    const route = peerRoute(bot, host.connectionId)

    return route && !targets.get(peerTargetKey(route))?.ready
  })

  for (const [key, own] of rest.length ? await readPeerTargets(rest, host.connectionId) : []) {
    // A current Hermes there needs no address, so its missing address is never what is wrong.
    if (own.ready || own.outdated || !targets.has(key)) {
      targets.set(key, own)
    }
  }

  return targets
}

async function planOn(
  host: CanonicalGroupRoute,
  snapshot: unknown,
  picked: RosterRow[],
  active: CanonicalGroupRoute
): Promise<GroupHostPlan> {
  const selection = picked.map(bot => seenFrom(bot, host.connectionId, active.connectionId))
  const alone = selection.every(bot => botOnConnection(bot, host.connectionId))
  const targets = alone ? NO_TARGETS : await hostTargets(host, snapshot, selection)
  const plan = groupCreationEngine(groupExecutionMode(snapshot), selection, host.connectionId, snapshot, targets)

  if (canCreateGroup(plan)) {
    return { ...plan, host, selection, targets }
  }
  const refused = [...targets.values()].find(target => !target.ready)

  // The Bot's machine is current; the one that would run the group chat is what needs the update.
  return refused &&
    !refused.ready &&
    refused.reason !== 'unreachable' &&
    !refused.outdated &&
    !seatsSavedMachines(snapshot)
    ? {
        engine: 'unavailable',
        reason: 'peer_owner_unavailable',
        connectionId: host.connectionId,
        connection:
          connectionName(picked.find(bot => machineOf(bot, active.connectionId) === host.connectionId)) || undefined
      }
    : plan
}

/** Ask the candidates in order. When none can run the group chat, say what This device found: it has
 *  every machine saved, so what stops it is a machine that really cannot be reached. */
export async function chooseGroupHost(
  picked: RosterRow[],
  active: CanonicalGroupRoute,
  snapshot: unknown
): Promise<GroupHostPlan> {
  const machines = [...new Set(picked.map(bot => machineOf(bot, active.connectionId)))]
  const gone = groupCreationEngine('canonical', picked, active.connectionId, {
    driver: true,
    persistent_process: true,
    methods: ['groups.peer.register']
  })

  if (gone.reason === 'route_unavailable') {
    return gone
  }
  const candidates = machines.length === 1 ? machines : [...new Set([active.connectionId, LOCAL, ...machines])]
  const refusals: { connectionId: string; plan: GroupHostPlan }[] = []

  for (const connectionId of candidates) {
    const host = hostRoute(connectionId, picked, active)

    const plan = await withDeadline(
      (async () =>
        planOn(
          host,
          connectionId === active.connectionId
            ? snapshot
            : await canonicalGroupRequest<unknown>(host, 'groups.capabilities'),
          picked,
          active
        ))(),
      picked.some(bot => bot.connectionKind === 'cloud') ? CLOUD_DEADLINE_MS : HOST_DEADLINE_MS
    ).catch((): GroupHostPlan => ({
      engine: 'unavailable',
      reason: 'unreachable',
      connectionId,
      connection: connectionName(picked.find(bot => machineOf(bot, active.connectionId) === connectionId)) || undefined
    }))

    if (canCreateGroup(plan)) {
      return plan
    }
    refusals.push({ connectionId, plan })
  }

  const names = (row: (typeof refusals)[number]) => Boolean(row.plan.connection)

  return (refusals.find(row => row.connectionId === LOCAL && names(row)) ?? refusals.find(names) ?? refusals[0]).plan
}

/** The plan for the picked Bots, chosen again when they, the window's connection or `attempt` change. */
export function useGroupHost(
  picked: RosterRow[],
  capability: GroupCapabilityState | null,
  mode: Parameters<typeof groupCreationEngine>[0],
  active: CanonicalGroupRoute | null,
  attempt: number
): GroupHostPlan {
  const epoch = useGatewayActivationEpoch()
  const snapshot = capability?.snapshot
  const waiting = mode === 'checking' || !active || picked.length < 2
  const key = JSON.stringify([
    active,
    epoch,
    attempt,
    picked
      .map(bot => [bot.connectionId, bot.name, bot.route, bot.installId, bot.sourceReachable, bot.sourceMissing])
      .sort()
  ])
  const [chosen, setChosen] = useState<{ key: string; snapshot: unknown; plan: GroupHostPlan } | null>(null)

  useEffect(() => {
    if (waiting || !active) {
      return
    }
    let cancelled = false
    void chooseGroupHost(picked, active, snapshot).then(plan => {
      if (!cancelled) {
        setChosen({ key, snapshot, plan })
      }
    })

    return () => {
      cancelled = true
    }
    // `key` holds everything the choice reads from `picked` and `active`.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, snapshot, waiting])

  if (waiting) {
    return groupCreationEngine(mode, [], active?.connectionId ?? null, snapshot)
  }

  // Bots of the window's own machine need no other one, so there is nothing to wait for.
  if (picked.every(bot => botOnConnection(bot, active!.connectionId))) {
    const plan = groupCreationEngine(mode, picked, active!.connectionId, snapshot)

    return canCreateGroup(plan) ? { ...plan, host: active!, selection: picked, targets: NO_TARGETS } : plan
  }

  return chosen?.key === key && chosen.snapshot === snapshot
    ? chosen.plan
    : { engine: 'checking', reason: 'capabilities_pending' }
}

/** Choose again right before the first write; a different answer than the one shown is refused, and
 *  the dialog then shows the new one for another deliberate Create. */
export async function revalidateGroupHost(
  route: CanonicalGroupRoute,
  capability: GroupCapabilityState | null,
  source: string,
  picked: RosterRow[],
  shown: GroupHostPlan,
  unavailable: string
) {
  const sourceCurrent = groupCreationSource(route, capability?.activationEpoch ?? -1)

  if (!capability || capability.source !== source || !sourceCurrent()) {
    throw new Error(unavailable)
  }
  const snapshot = await canonicalGroupRequest<unknown>(route, 'groups.capabilities').catch(() => null)
  const plan = await chooseGroupHost(picked, route, snapshot)

  if (
    !sourceCurrent() ||
    !canCreateGroup(plan) ||
    plan.engine !== shown.engine ||
    plan.host?.connectionId !== shown.host?.connectionId ||
    !plan.host ||
    !plan.selection ||
    !plan.targets
  ) {
    throw new Error(unavailable)
  }

  return { engine: plan.engine, host: plan.host, selection: plan.selection, targets: plan.targets, sourceCurrent }
}
