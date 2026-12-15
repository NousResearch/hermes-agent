import { atom } from 'nanostores'

import type { DesktopAgentRoster, DesktopConnectionsRegistry, DesktopRosterAgent } from '@/global'
import { $connectionsRegistry, sshRemoteProfile } from '@/store/connection-registry-state'
import { noteRosterAnswered } from '@/store/connection-sockets'

// The union agent roster — every profile on every registered gateway — as
// Electron enumerates it over REST/SSH (`hermes:agents:roster`). Bot Mode and
// the Capabilities scope selector already read it; the Sessions profile rail
// is its third consumer. Fetched on demand only (mount / focus / registry
// change), never on a timer: the multi-connection docs rule out periodic
// fleet polling from the sidebar.
export const $fleetRoster = atom<DesktopAgentRoster | null>(null)

/**
 * The profile an agent is on its backend, the name that backend reports for it (requests, `off_profiles`):
 * a managed SSH connection's `remoteProfile` (the connection's own route), else the roster's target for
 * that row, else the Desktop name. Null while neither the connection registry nor a roster row knows.
 */
export function agentBackendProfile(
  owner: { connectionId: null | string; profile: string },
  roster: DesktopAgentRoster | null = $fleetRoster.get(),
  registry: DesktopConnectionsRegistry | null = $connectionsRegistry.get()
): null | string {
  if (!owner.connectionId || owner.connectionId === 'local') {
    return owner.profile
  }

  const pinned = sshRemoteProfile(owner.connectionId, registry)
  const row = roster?.agents.find(agent => agent.connectionId === owner.connectionId && agent.profile === owner.profile)

  return pinned || row?.targetProfile || (pinned === undefined ? null : owner.profile)
}

// An unchanged inventory may still have new presentation data on its open SSH sockets.
// Notify only after a real bridge read, not on cache hits or identity-only updates.
const rosterReaders = new Set<(roster: DesktopAgentRoster) => void>()

export function onFleetRosterRead(reader: (roster: DesktopAgentRoster) => void) {
  rosterReaders.add(reader)
  return () => rosterReaders.delete(reader)
}

const FLEET_ROSTER_STALE_MS = 60_000
// Focus/mount may retry a partial result sooner, but never on every event.
const FLEET_ROSTER_RETRY_MS = 5_000

let fetchedAt = 0
let inflight: null | Promise<void> = null
let forcedRefresh: null | Promise<void> = null

type DesktopRosterSource = DesktopAgentRoster['sources'][number]

function sameAgent(a: DesktopRosterAgent, b: DesktopRosterAgent): boolean {
  if (a === b) {
    return true
  }

  return (
    a.connectionId === b.connectionId &&
    a.connectionKind === b.connectionKind &&
    a.connectionLabel === b.connectionLabel &&
    a.profile === b.profile &&
    a.targetProfile === b.targetProfile &&
    a.handle === b.handle &&
    a.reachable === b.reachable &&
    a.profileMetadata?.display_name === b.profileMetadata?.display_name &&
    a.profileMetadata?.title === b.profileMetadata?.title
  )
}

function sameSource(a: DesktopRosterSource, b: DesktopRosterSource): boolean {
  if (a === b) {
    return true
  }

  return (
    a.connectionId === b.connectionId &&
    a.label === b.label &&
    a.kind === b.kind &&
    a.reachable === b.reachable &&
    a.error === b.error &&
    a.needsSignIn === b.needsSignIn &&
    a.installId === b.installId
  )
}

function sameFleetRoster(a: DesktopAgentRoster | null, b: DesktopAgentRoster): boolean {
  if (!a) {
    return false
  }

  if (a === b) {
    return true
  }

  return (
    a.primaryConnectionId === b.primaryConnectionId &&
    a.sources.length === b.sources.length &&
    a.agents.length === b.agents.length &&
    a.sources.every((source, i) => sameSource(source, b.sources[i])) &&
    a.agents.every((agent, i) => sameAgent(agent, b.agents[i]))
  )
}

/** Carry settled agents forward when a source fails transiently (`!reachable` and not an explicit
 *  `connect-on-demand` deferral), while still dropping removed connections, respecting Electron's
 *  same-install deduplication on failover, and accepting authoritative updates from reachable
 *  sources. Keeps reference identity on no-op refreshes. */
export function reconcileFleetRoster(
  previous: DesktopAgentRoster | null,
  incoming: DesktopAgentRoster
): DesktopAgentRoster {
  let candidate = incoming

  if (previous?.agents.length) {
    const incomingBySource = new Set(incoming.agents.map(agent => agent.connectionId))
    const failedWithoutAgents = new Set(
      incoming.sources
        .filter(
          source =>
            !source.reachable && source.error !== 'connect-on-demand' && !incomingBySource.has(source.connectionId)
        )
        .map(source => source.connectionId)
    )

    if (failedWithoutAgents.size > 0) {
      const prevInstallBySource = new Map(
        previous.sources.filter(source => source.installId).map(source => [source.connectionId, source.installId!])
      )
      const incomingInstallBySource = new Map(
        incoming.sources.filter(source => source.installId).map(source => [source.connectionId, source.installId!])
      )
      const incomingInstallProfiles = new Set<string>()

      for (const agent of incoming.agents) {
        const installId = incomingInstallBySource.get(agent.connectionId)

        if (installId) {
          incomingInstallProfiles.add(`${installId}\0${agent.profile}`)
        }
      }

      const carried = previous.agents.filter(agent => {
        if (!failedWithoutAgents.has(agent.connectionId)) {
          return false
        }

        const installId = prevInstallBySource.get(agent.connectionId)

        return !installId || !incomingInstallProfiles.has(`${installId}\0${agent.profile}`)
      })

      if (carried.length > 0) {
        const carriedConnections = new Set(carried.map(agent => agent.connectionId))
        const sources = incoming.sources.map(source => {
          if (source.installId || !carriedConnections.has(source.connectionId)) {
            return source
          }

          const priorInstallId = prevInstallBySource.get(source.connectionId)

          return priorInstallId ? { ...source, installId: priorInstallId } : source
        })

        candidate = { ...incoming, agents: [...incoming.agents, ...carried], sources }
      }
    }
  }

  return sameFleetRoster(previous, candidate) ? previous! : candidate
}

/** A directory-only listing says nothing about the socket's last known name. Never carry a
 *  title across a change of install, listed profile or backend target, even if the id is reused. */
function retainSshNames(previous: DesktopAgentRoster, next: DesktopAgentRoster): DesktopAgentRoster {
  const identities = (roster: DesktopAgentRoster) => {
    const installs = new Map(roster.sources.map(s => [s.connectionId, s.installId]))
    return (agent: DesktopRosterAgent) => {
      const install = installs.get(agent.connectionId)
      return install && agent.connectionKind === 'ssh'
        ? JSON.stringify([agent.connectionId, install, agent.profile, agent.targetProfile])
        : null
    }
  }
  const priorKey = identities(previous)
  const nextKey = identities(next)
  const names = new Map(previous.agents.map(agent => [priorKey(agent), agent.profileMetadata]))
  const agents = next.agents.map(agent => {
    const key = nextKey(agent)
    const prior = key && names.get(key)
    return prior && !agent.profileMetadata ? { ...agent, profileMetadata: prior } : agent
  })
  return { ...next, agents }
}

export async function refreshFleetRoster(options: { force?: boolean } = {}): Promise<void> {
  const bridge = window.hermesDesktop?.getAgentRoster

  if (!bridge) {
    return
  }

  const current = $fleetRoster.get()
  const incomplete = current?.sources.some(
    source => !source.reachable && source.error !== 'connect-on-demand' && !source.needsSignIn
  )
  const staleMs = incomplete ? FLEET_ROSTER_RETRY_MS : FLEET_ROSTER_STALE_MS

  if (!options.force && current && Date.now() - fetchedAt < staleMs) {
    return
  }

  if (inflight) {
    if (options.force) {
      forcedRefresh ??= inflight.then(() => {
        forcedRefresh = null

        return refreshFleetRoster({ force: true })
      })

      return forcedRefresh
    }

    return inflight
  }

  const askedAt = Date.now()

  inflight = bridge()
    .then(roster => {
      const previous = $fleetRoster.get()
      const next = reconcileFleetRoster(
        previous,
        previous && roster.sources.some(s => s.kind === 'ssh') ? retainSshNames(previous, roster) : roster
      )

      if (next !== previous) {
        $fleetRoster.set(next)
      }

      fetchedAt = Date.now()
      noteRosterAnswered(askedAt, roster.sources)
      rosterReaders.forEach(reader => reader(next))
    })
    .catch((error: unknown) => {
      // A failed enumeration keeps the last roster: the rail should not lose
      // a machine's squares because one refresh hit a sleeping box.
      console.warn('[fleet-roster] enumeration failed; keeping the previous roster', error)
    })
    .finally(() => {
      inflight = null
    })

  return inflight
}

/** @internal */
export function _resetFleetRosterForTests(): void {
  $fleetRoster.set(null)
  fetchedAt = 0
  inflight = null
  forcedRefresh = null
}
