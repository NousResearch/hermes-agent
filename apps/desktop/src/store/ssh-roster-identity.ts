import type { DesktopAgentRoster, DesktopRosterAgent } from '@/global'
import type { HermesGateway } from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster, agentBackendProfile, onFleetRosterRead, reconcileFleetRoster } from '@/store/fleet-roster'
import { gatewayRouteState } from '@/store/gateway'
import { onSecondaryRouteOpened } from '@/store/gateway-kept-routes'
import { captureAvatarRead, mirrorProfileAvatar, type ProfilesListRow } from '@/store/portal-agent-avatar-sync'
import { secondaryWindowOwnerRoute } from '@/store/windows'

interface SocketRead {
  connectionId: string
  installId?: string
  gateway: HermesGateway
  targets: Map<string, string>
}

// Inventory and sockets can settle in either order. Look up already-open routes only: a sidebar
// paint must never activate a profile, dial SSH or start a dashboard. Prefer the exact route for
// isolated backends; the kept home socket can answer for other profiles it actually lists.
function openSocket(id: string, profile: string, target: string) {
  return (
    gatewayRouteState(id, profile).gateway ??
    gatewayRouteState(id, target).gateway ??
    gatewayRouteState(id, 'default').gateway
  )
}

function sshSources(roster: DesktopAgentRoster) {
  const pinned = secondaryWindowOwnerRoute()?.connectionId
  const registry = $connectionsRegistry.get()
  const sources = new Map<string, string | undefined>()
  for (const source of roster.sources) {
    const id = source.connectionId
    const saved = registry?.connections.find(c => c.id === id)
    if (
      source.kind !== 'ssh' ||
      !id.trim() ||
      id !== id.trim() ||
      (registry && saved?.kind !== 'ssh') ||
      (saved?.installId && source.installId && saved.installId !== source.installId) ||
      id === 'local' ||
      (pinned && pinned !== id)
    ) {
      continue
    }
    sources.set(id, source.installId || saved?.installId)
  }
  return sources
}

function planReads(roster: DesktopAgentRoster) {
  const sources = sshSources(roster)
  const reads = new Map<HermesGateway, SocketRead>()
  for (const agent of roster.agents) {
    const id = agent.connectionId
    if (!sources.has(id) || agent.connectionKind !== 'ssh' || agent.reachable === false) {
      continue
    }
    const target = agentBackendProfile(agent, roster)
    if (!target) {
      continue
    }
    const gateway = openSocket(id, agent.profile, target)
    if (!gateway) {
      continue
    }
    const read = reads.get(gateway) ?? {
      connectionId: id,
      installId: sources.get(id),
      gateway,
      targets: new Map<string, string>()
    }
    if (read.connectionId === id) {
      read.targets.set(agent.profile, target)
      reads.set(gateway, read)
    }
  }
  return reads
}

function withName(agent: DesktopRosterAgent, row: ProfilesListRow) {
  const title = (row.ui_meta?.['hermes-bots'] as { title?: unknown } | undefined)?.title
  return {
    ...agent,
    profileMetadata: {
      ...agent.profileMetadata,
      title: typeof title === 'string' ? title.trim() : '',
      display_name: typeof row.display_name === 'string' ? row.display_name.trim() : ''
    }
  }
}

async function readIdentities(read: SocketRead, current: () => boolean) {
  const { connectionId, installId, gateway, targets } = read
  const guards = new Map(Array.from(targets.keys(), profile => [profile, captureAvatarRead({ connectionId, profile })]))
  const result = await gateway.request<{ install_id?: string; profiles?: ProfilesListRow[] }>('profiles.list', {
    include_sessions: false
  })
  const roster = $fleetRoster.get()
  if (!roster || !current() || !Array.isArray(result?.profiles) || (installId && result.install_id !== installId)) {
    return
  }
  const profiles = new Map(result.profiles.filter(row => row?.name).map(row => [row.name, row]))
  const appearances: Array<() => Promise<void>> = []
  const agents = roster.agents.map(agent => {
    const target = targets.get(agent.profile)
    const row = target && profiles.get(target)
    if (!target || !row || agent.connectionId !== connectionId || agent.reachable === false) {
      return agent
    }
    const isCurrent = () =>
      current() &&
      gateway === openSocket(connectionId, agent.profile, target) &&
      agentBackendProfile(agent) === target &&
      $fleetRoster
        .get()
        ?.sources.some(
          s => s.connectionId === connectionId && s.kind === 'ssh' && (!s.installId || s.installId === installId)
        )
    if (!isCurrent()) {
      return agent
    }
    const canPaint = () => Boolean(isCurrent() && guards.get(agent.profile)?.())
    appearances.push(async () => {
      if (canPaint()) {
        await mirrorProfileAvatar(
          agent,
          row,
          () => gateway.request('profiles.get_asset', { name: target, asset: 'avatar' }),
          canPaint
        )
      }
    })
    return withName(agent, row)
  })
  const next = reconcileFleetRoster(roster, { ...roster, agents })
  if (next !== roster) {
    $fleetRoster.set(next)
  }
  // Photos are optional and potentially large. Publish names first; bound asset reads per socket.
  for (const paint of appearances) {
    await paint()
  }
}

// The directory and sidebar share one observer. A later roster can retire a read, but a
// different machine opening mid-request must not cancel this one's photo or issue a second list.
const observers = new Set<symbol>()
let stop: () => void
export function watchSshRosterIdentities() {
  const token = Symbol()
  observers.add(token)
  if (observers.size === 1) {
    stop = observeSshRoster()
  }
  return () => {
    if (observers.delete(token) && !observers.size) {
      stop()
    }
  }
}

function observeSshRoster() {
  const pending = new Map<HermesGateway, SocketRead>()
  const sync = (only?: string) => {
    const roster = $fleetRoster.get()
    const plan = roster ? planReads(roster) : new Map<HermesGateway, SocketRead>()
    for (const gateway of pending.keys()) {
      if (!plan.has(gateway)) {
        pending.delete(gateway)
      }
    }
    for (const [gateway, read] of plan) {
      const prev = pending.get(gateway)
      if (only && only !== read.connectionId) {
        continue
      }
      if (
        prev &&
        prev.connectionId === read.connectionId &&
        prev.installId === read.installId &&
        prev.targets.size === read.targets.size &&
        [...read.targets].every(([p, t]) => prev.targets.get(p) === t)
      ) {
        continue
      }
      pending.set(gateway, read)
      const current = () => pending.get(gateway) === read
      void readIdentities(read, current)
        .catch(() => undefined)
        .finally(() => {
          if (current()) {
            pending.delete(gateway)
          }
        })
    }
  }
  const offRoster = onFleetRosterRead(() => sync())
  const offRegistry = $connectionsRegistry.listen(() => sync())
  const offOpen = onSecondaryRouteOpened(sync)
  sync()
  return () => {
    pending.clear()
    offRoster()
    offRegistry()
    offOpen()
  }
}
