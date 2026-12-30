/**
 * Whether a background read must leave a Portal-picked agent alone because it is not awake. The
 * local gateway answers this for the rows it saved (cloud-gateway-machines.ts); Hermes Light has
 * none, so its rows ask the Portal's own listing.
 */

import type { CloudAgentSummary } from './cloud-discovery'

/** A listing older than this says nothing; it is refreshed a little sooner, so reads rarely wait. */
const LISTING_MAX_AGE_MS = 60_000
const LISTING_REFRESH_MS = 45_000
const FAILED_RETRY_MS = 15_000
const LISTING_WAIT_MS = 1_500

export interface PortalAgentSleepDeps {
  listAgents: () => Promise<CloudAgentSummary[]>
  signedIn: () => boolean
  normalizeUrl: (url: string) => string
  /** A listing that settled after a read stopped waiting for it: the roster should be read again. */
  onLateListing?: () => void
  log: (line: string) => void
}

export function createPortalAgentSleep(deps: PortalAgentSleepDeps) {
  let agents: CloudAgentSummary[] | null = null
  let listedAt = 0
  let nextListingAt = 0
  let flight: null | Promise<void> = null
  let missed = false
  let revision = 0

  /** A listing fetched elsewhere. Setup fetches one just before it saves agents, maybe of a new account. */
  function listed(found: CloudAgentSummary[]): void {
    revision++
    agents = found
    listedAt = Date.now()
    nextListingAt = listedAt + LISTING_REFRESH_MS

    if (missed) {
      missed = false
      deps.onLateListing?.()
    }
  }

  async function list(): Promise<void> {
    const asked = revision

    try {
      const found = await deps.listAgents()

      if (asked === revision) {
        listed(found)
      }
    } catch (error) {
      nextListingAt = Date.now() + FAILED_RETRY_MS
      deps.log(
        `[cloud] could not check which agents are asleep: ${error instanceof Error ? error.message : String(error)}`
      )
    } finally {
      flight = null
    }
  }

  const current = () => (Date.now() - listedAt < LISTING_MAX_AGE_MS ? agents : null)

  async function asleep(agentId: string, url?: string): Promise<boolean> {
    // Without a session the dial fails before it reaches the agent, and says a sign-in is needed.
    if (!deps.signedIn()) {
      return false
    }

    if (!flight && Date.now() >= nextListingAt) {
      flight = list()
    }

    if (flight && !current()) {
      const slow = Promise.withResolvers<void>()
      const timer = setTimeout(slow.resolve, LISTING_WAIT_MS)
      await Promise.race([flight, slow.promise])
      clearTimeout(timer)
    }

    const known = current()

    // No current listing is unknown, and unknown is asleep.
    if (!known) {
      missed = true

      return true
    }

    // The address first: the Portal can put another agent there, and a read would wake that one.
    const atAddress = known.filter(
      ({ dashboardUrl }) => url && dashboardUrl && deps.normalizeUrl(dashboardUrl) === deps.normalizeUrl(url)
    )
    const reached = atAddress.length ? atAddress : known.filter(({ id }) => id === agentId)

    // An agent the Portal no longer lists dials, so its row can say why it fails.
    return reached.some(agent => agent.isSleeping === true || agent.status.toUpperCase() !== 'RUNNING')
  }

  return { asleep, listed }
}
