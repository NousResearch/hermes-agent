import { connectorTitle } from '@/lib/connector-tools'

import type {
  ConnectorCardModel,
  ConnectorFact,
  ConnectorReason,
  ConnectorsFilter,
  ConnectorState,
  ConnectorStateWord,
  ConnectorVerb,
  ConnectorWayHosted,
  ConnectorWayLocal,
  ConnectorWays,
  HostedConnectorInput,
  HostedPhase,
  LocalServerInput,
  LocalServerStatus
} from './types'

export const EMPTY_CONNECTORS_FILTER: ConnectorsFilter = { query: '', segment: 'all' }

interface Phase {
  reason: ConnectorReason['key'] | undefined
  state: ConnectorState
  verb: ConnectorVerb | undefined
}

const HOSTED_PHASES = {
  active: { reason: undefined, state: 'connected', verb: undefined },
  expired: { reason: 'reconnect', state: 'expired', verb: 'reconnect' },
  failed: { reason: 'reconnect', state: 'broken', verb: 'tryAgain' },
  inactive: { reason: 'reconnect', state: 'expired', verb: 'reconnect' },
  pending: { reason: 'finishSignIn', state: 'connecting', verb: 'stopWaiting' },
  revoked: { reason: 'reconnect', state: 'expired', verb: 'reconnect' }
} satisfies Record<string, Phase>

const UNKNOWN_HOSTED_PHASE: Phase = { reason: undefined, state: 'unknown', verb: undefined }

function hostedPhaseFor(status: string): Phase {
  if (!Object.hasOwn(HOSTED_PHASES, status)) {
    return UNKNOWN_HOSTED_PHASE
  }

  // SAFETY: guarded by `Object.hasOwn` on the line above.
  return HOSTED_PHASES[status as keyof typeof HOSTED_PHASES]
}

const LOCAL_PHASES = {
  error: { reason: 'serverError', state: 'broken', verb: 'openLogs' },
  'needs-auth': { reason: 'serverNeedsAuth', state: 'broken', verb: 'authenticate' },
  off: { reason: undefined, state: 'off', verb: undefined },
  ok: { reason: undefined, state: 'connected', verb: undefined },
  probing: { reason: undefined, state: 'connecting', verb: undefined },
  unknown: { reason: undefined, state: 'connecting', verb: undefined }
} satisfies Record<LocalServerStatus, Phase>

const HOSTED_WORDS = {
  available: 'available',
  broken: 'couldNotConnect',
  connected: 'connected',
  connecting: 'connecting',
  expired: 'accessExpired',
  off: 'offForYou',
  unknown: 'connectionUnknown'
} satisfies Record<ConnectorState, ConnectorStateWord>

const LOCAL_WORDS = {
  available: 'available',
  broken: 'serverError',
  connected: 'serverOn',
  connecting: 'serverConnecting',
  expired: 'serverError',
  off: 'serverOff',
  unknown: 'serverConnecting'
} satisfies Record<ConnectorState, ConnectorStateWord>

export function hostedWay(row: HostedConnectorInput): ConnectorWayHosted {
  const base = {
    accountLabel: row.accountLabel,
    accounts: row.accounts ?? [],
    connected: row.connected,
    connectedAt: row.connectedAt,
    disabledTools: row.disabledTools,
    retiredAccounts: row.retiredAccounts ?? []
  }

  if (row.orgLocked) {
    return { ...base, offBy: 'org', state: 'off' }
  }

  if (!row.enabled) {
    return { ...base, offBy: 'me', state: 'off', verb: 'turnBackOn' }
  }

  const status = row.connectionStatus ?? 'active'
  const phase = row.connected ? hostedPhaseFor(status) : undefined

  if (!phase) {
    return { ...base, state: 'available', verb: 'connect' }
  }

  if (phase.state === 'connecting') {
    return {
      ...base,
      accountLabel: undefined,
      connectedAt: undefined,
      reason: { key: 'finishSignIn' },
      state: phase.state,
      verb: phase.verb
    }
  }

  return {
    ...base,
    fact:
      phase.state === 'connected' && row.toolsOff && row.toolsOff > 0
        ? { count: row.toolsOff, key: 'toolsOff' }
        : undefined,
    reason: phase.reason
      ? { key: phase.reason, text: phase.reason === 'reconnect' ? row.statusReason : undefined }
      : undefined,
    state: phase.state,
    verb: phase.verb
  }
}

function localFact(server: LocalServerInput, state: ConnectorState): ConnectorFact | undefined {
  if (state !== 'connected' || server.unused === true || server.toolsTotal === undefined) {
    return undefined
  }

  if (server.toolsOn === undefined) {
    return { count: server.toolsTotal, key: 'tools' }
  }

  return server.toolsOn < server.toolsTotal
    ? { count: server.toolsTotal, key: 'toolsSomeOn', on: server.toolsOn }
    : { count: server.toolsOn, key: 'toolsOn' }
}

export function localWay(server: LocalServerInput): ConnectorWayLocal {
  const status: LocalServerStatus = server.enabled ? server.status : 'off'
  const phase = LOCAL_PHASES[status]

  return {
    authType: server.authType,
    canAuthenticate: server.canAuthenticate,
    fact: localFact(server, phase.state),
    plugin: server.plugin,
    reason: phase.reason ? { key: phase.reason } : undefined,
    serverEnabled: server.enabled,
    serverName: server.name,
    state: phase.state,
    target: server.target,
    toolsFilter: server.toolsFilter,
    unused: server.unused,
    verb: phase.verb === 'authenticate' && server.canAuthenticate === false ? 'openLogs' : phase.verb
  }
}

/** Draws a flipped switch at its new value while the save is still on its way. */
export function showSwitching(
  servers: readonly LocalServerInput[],
  switching: Readonly<Record<string, boolean>>
): LocalServerInput[] {
  return servers.map(server => {
    const enabled = switching[server.name]

    return enabled === undefined || enabled === server.enabled
      ? server
      : { ...server, enabled, status: enabled ? 'probing' : 'off' }
  })
}

export function hostedStateWord(way: ConnectorWayHosted): ConnectorStateWord {
  return way.offBy === 'org' ? 'offByYourOrganisation' : HOSTED_WORDS[way.state]
}

export function localWord(way: ConnectorWayLocal): ConnectorStateWord {
  if (way.reason?.key === 'serverNeedsAuth') {
    return 'serverNeedsAuth'
  }

  return way.state === 'connected' && way.unused === true ? 'serverOnUnused' : LOCAL_WORDS[way.state]
}

export interface MergeCardInput {
  description?: string
  inCatalog: boolean
  name: string
  slug: string
  ways: ConnectorWays
}

export function mergeCard({ description, inCatalog, name, slug, ways }: MergeCardInput): ConnectorCardModel {
  const base = { description, inCatalog, name, slug, ways }

  if (ways.hosted) {
    const way = ways.hosted

    return {
      ...base,
      fact: way.fact,
      offBy: way.offBy,
      reason: way.reason,
      residency: 'hosted',
      state: way.state,
      stateWord: hostedStateWord(way),
      verb: way.verb
    }
  }

  const way = ways.local

  return {
    ...base,
    fact: way.fact,
    offBy: way.state === 'off' ? 'me' : undefined,
    plugin: way.plugin,
    reason: way.reason,
    residency: 'local',
    state: way.state,
    stateWord: localWord(way),
    verb: way.verb
  }
}

export function forgetAbandoned(
  rows: readonly HostedConnectorInput[],
  abandoned: ReadonlySet<string>
): HostedConnectorInput[] {
  return rows.map(row =>
    abandoned.has(row.slug) && row.connectionStatus === 'pending'
      ? {
          ...row,
          accountLabel: undefined,
          accounts: row.accounts?.filter(account => account.status !== 'pending'),
          connected: false,
          connectedAt: undefined,
          connectionStatus: undefined
        }
      : row
  )
}

export function localServerName(card: ConnectorCardModel): string {
  return card.ways.local?.serverName ?? card.slug
}

export interface DeriveCardsInput {
  hosted: readonly HostedConnectorInput[]
  local: readonly LocalServerInput[]
  titles?: Readonly<Record<string, string>>
}

export const hostedCardKey = (slug: string) => `hosted:${slug}`

export const localCardKey = (name: string) => `local:${name}`

export const cardKey = (card: ConnectorCardModel): string =>
  card.ways.hosted === null ? localCardKey(card.slug) : hostedCardKey(card.slug)

// A configured server is its own card, keyed by its config name, so a deep link can still address it.
export function deriveCards({ hosted, local, titles = {} }: DeriveCardsInput): ConnectorCardModel[] {
  const cards = new Map<string, ConnectorCardModel>()

  for (const row of hosted) {
    cards.set(
      hostedCardKey(row.slug),
      mergeCard({
        description: row.description,
        inCatalog: row.inCatalog ?? false,
        name: titles[row.slug] ?? connectorTitle(row.slug),
        slug: row.slug,
        ways: { hosted: hostedWay(row), local: null }
      })
    )
  }

  for (const server of local) {
    cards.set(
      localCardKey(server.name),
      mergeCard({
        inCatalog: false,
        name: titles[server.name] ?? server.title ?? connectorTitle(server.name),
        slug: server.name,
        ways: { hosted: null, local: localWay(server) }
      })
    )
  }

  return [...cards.values()]
}

export interface HostedPhaseInput {
  available?: boolean
  errored: boolean
  pending: boolean
  reason: null | string
}

export function hostedPhase({ available, errored, pending, reason }: HostedPhaseInput): HostedPhase {
  if (reason === 'NEEDS_NOUS_AUTH') {
    return 'signedOut'
  }

  if (reason === 'CONNECTORS_UNAVAILABLE') {
    return 'unavailable'
  }

  if (errored) {
    return 'failed'
  }

  if (pending) {
    return 'loading'
  }

  return available === false ? 'unavailable' : 'ready'
}

interface CatalogRead {
  errored: boolean
  /** The account list brought rows of its own. */
  listed: boolean
  pending: boolean
  reason: null | string
}

/** The page's phase from both reads. The account list answers a signed-out caller from this machine, with no
 *  apps and no network, so on its own it cannot say that there are none: the catalog has to answer too. */
export function catalogPhase(list: HostedPhase, { errored, listed, pending, reason }: CatalogRead): HostedPhase {
  if (list !== 'ready' || reason === 'CONNECTORS_UNAVAILABLE') {
    return list
  }

  if (errored) {
    return reason === 'NEEDS_NOUS_AUTH' && !listed ? 'signedOut' : 'failed'
  }

  return pending ? 'loading' : 'ready'
}
