import { type ReadableAtom } from 'nanostores'

import type { DesktopConnectionKind } from '@/global'
import { Codecs, persistentAtom } from '@/lib/persisted'
import type { UiPreferencesSnapshot, UiPreferencesWrite } from '@/lib/ui-preferences/sync'

import { rebaseWrite } from '../../../shared/src/ui-preferences-merge'

import { $portalAgentChatOrder, type AgentChatOrder, agentSidebarKey, isAgentChatOrder } from './agent-sidebar-preferences'
import { $connectionsRegistry } from './connection-registry-state'
import { $portalAgentOrderByMachine, $portalProjectOrderByAgent, $portalSectionOrder } from './portal-agent-order'

// The sidebar order of a remote machine's agents, kept on that machine (#170471). The shared
// preferences belong to one computer, so a Desktop app connected to a remote machine and that
// machine's own Webapp each had an order. Instead, the remote machine's store holds the order of ITS
// agents, one per account, and every client connected with that account follows. Three-way merged
// per connection against the last value both sides had, so a change on either side wins over an
// unchanged one.
// A remote entry says `local` / `[null, profile]` where this client says the connection's id. The
// order of the machines themselves stays here: no two clients list the same machines.

const PATH = '/api/ui-preferences'
const POLL_MS = 10_000
const CHANGE_DELAY_MS = 300
const TIMEOUT_MS = 10_000

const AGENTS = 'hermes.desktop.portalSidebar.agentOrderByMachine.v1'
const CHATS = 'hermes.desktop.portalSidebar.agentChatOrder.v1'
const PROJECTS = 'hermes.desktop.portalSidebar.projectOrderByAgent.v1'
const SECTIONS = 'hermes.desktop.portalSidebar.sectionOrder.v1'
const LOCAL = 'local'

/** On by default: the remote machine keeps one order per account, so it is always this person's own. */
export const $followGatewayOrder = persistentAtom(
  'hermes.desktop.portalSidebar.followGatewayOrder.v1',
  true,
  Codecs.bool
)

/** A machine that can have such a store: not this one, and not SSH, which serves no Webapp. */
export const sharesSidebarOrder = (row: { kind: DesktopConnectionKind }): boolean =>
  row.kind !== 'local' && row.kind !== 'ssh'

type ByAgent = Record<string, unknown>
type Kind = typeof AGENTS | typeof CHATS | typeof PROJECTS | typeof SECTIONS
/** An order as written in the store; `account` with what both sides had last, per connection. */
type Common = Partial<Record<'account' | Kind, string>>

const $common = persistentAtom<Record<string, Common>>('hermes.desktop.portalSidebar.gatewayOrderBase.v1', {})

/** Test seam. */
export const forgetGatewayOrderBase = (): void => $common.set({})

/** The orders kept per agent, each in a record keyed by `agentSidebarKey`. */
const PER_AGENT = {
  [CHATS]: {
    get: (): ByAgent => $portalAgentChatOrder.get(),
    isOrder: isAgentChatOrder,
    set: (all: ByAgent) => $portalAgentChatOrder.set(all as Record<string, AgentChatOrder>)
  },
  [PROJECTS]: {
    get: (): ByAgent => $portalProjectOrderByAgent.get(),
    isOrder: (value: unknown) => Array.isArray(value) && value.every(id => typeof id === 'string'),
    set: (all: ByAgent) => $portalProjectOrderByAgent.set(all as Record<string, string[]>)
  }
}

const PER_AGENT_KINDS = [CHATS, PROJECTS] as const

const parse = <T extends object>(raw: null | string | undefined, fallback: T): T => {
  try {
    const value = JSON.parse(raw ?? '') as unknown

    return value && typeof value === 'object' ? (value as T) : fallback
  } catch {
    return fallback
  }
}

/** `[from, profile]` as `[to, profile]`; null when the key names another machine. */
function rekey(key: string, from: string, to: string): null | string {
  const [connectionId, profile] = parse<unknown[]>(key, [])

  return typeof profile === 'string' && (connectionId ?? LOCAL) === from
    ? agentSidebarKey({ connectionId: to, profile })
    : null
}

const rekeyAll = (keys: string[], from: string, to: string) =>
  keys.map(key => rekey(key, from, to)).filter((key): key is string => key !== null)

/** One machine's agents out of a per-agent record, under their keys for `to`. */
const agentsOf = (all: ByAgent, from: string, to: string): ByAgent =>
  Object.fromEntries(
    Object.entries(all).flatMap(([key, order]) => {
      const own = rekey(key, from, to)

      return own ? [[own, order]] : []
    })
  )

/** The same record without them. */
const othersThan = (all: ByAgent, machine: string): ByAgent =>
  Object.fromEntries(Object.entries(all).filter(([key]) => !rekey(key, machine, LOCAL)))

const written = (kind: Kind, order: object | undefined): Common =>
  order && Object.keys(order).length > 0 ? { [kind]: JSON.stringify(order) } : {}

/** This client's order for `connectionId`, as that machine's own store writes it. */
function mineFor(connectionId: string): Common {
  const agents = $portalAgentOrderByMachine.get()[connectionId]

  return {
    ...written(AGENTS, agents && rekeyAll(agents, connectionId, LOCAL)),
    ...written(CHATS, agentsOf(PER_AGENT[CHATS].get(), connectionId, LOCAL)),
    ...written(PROJECTS, agentsOf(PER_AGENT[PROJECTS].get(), connectionId, LOCAL)),
    ...written(SECTIONS, $portalSectionOrder.get())
  }
}

/** The remote store's own record of one kind, without entries this version cannot read. */
const theirRecord = (kind: (typeof PER_AGENT_KINDS)[number], raw: string | undefined): ByAgent =>
  agentsOf(
    Object.fromEntries(Object.entries(parse<ByAgent>(raw, {})).filter(([, order]) => PER_AGENT[kind].isOrder(order))),
    LOCAL,
    LOCAL
  )

/** The same out of the remote machine's store. */
function theirsIn(values: UiPreferencesSnapshot['values']): Common {
  return {
    ...written(AGENTS, parse<Record<string, string[]>>(values[AGENTS], {})[LOCAL]),
    ...written(CHATS, theirRecord(CHATS, values[CHATS])),
    ...written(PROJECTS, theirRecord(PROJECTS, values[PROJECTS])),
    ...written(SECTIONS, parse<string[]>(values[SECTIONS], []))
  }
}

/** Both sides merged. On first contact the order already on the machine counts, for each agent it has one for. */
function merge(base: Common | undefined, theirs: Common, mine: Common): Common {
  const merged: Common = {}

  for (const kind of [AGENTS, CHATS, PROJECTS, SECTIONS] as const) {
    const remote = theirs[kind]
    const local = mine[kind]
    const last = base?.[kind]
    let value = remote ?? local

    if (remote !== undefined && local !== undefined) {
      if (last !== undefined) {
        value = rebaseWrite(last, remote, local) ?? undefined
      } else if (kind === CHATS || kind === PROJECTS) {
        value = JSON.stringify({ ...parse<ByAgent>(local, {}), ...parse<ByAgent>(remote, {}) })
      }
    }

    if (value) {
      merged[kind] = value
    }
  }

  return merged
}

function adopt(connectionId: string, merged: Common, mine: Common): void {
  if (merged[AGENTS] && merged[AGENTS] !== mine[AGENTS]) {
    const agents = rekeyAll(parse<string[]>(merged[AGENTS], []), LOCAL, connectionId)
    $portalAgentOrderByMachine.set({ ...$portalAgentOrderByMachine.get(), [connectionId]: agents })
  }

  for (const kind of PER_AGENT_KINDS) {
    if (merged[kind] && merged[kind] !== mine[kind]) {
      const { get, set } = PER_AGENT[kind]
      set({ ...othersThan(get(), connectionId), ...agentsOf(parse<ByAgent>(merged[kind], {}), LOCAL, connectionId) })
    }
  }

  if (merged[SECTIONS] && merged[SECTIONS] !== mine[SECTIONS]) {
    $portalSectionOrder.set(parse<string[]>(merged[SECTIONS], []))
  }
}

/** The write that brings the remote store to `merged`, or null when it has all of it. */
function writeFor(values: UiPreferencesSnapshot['values'], theirs: Common, merged: Common): null | UiPreferencesWrite {
  const next: Record<string, string> = {}

  if (merged[AGENTS] && merged[AGENTS] !== theirs[AGENTS]) {
    next[AGENTS] = JSON.stringify({ ...parse<ByAgent>(values[AGENTS], {}), [LOCAL]: parse<string[]>(merged[AGENTS], []) })
  }

  for (const kind of PER_AGENT_KINDS) {
    if (merged[kind] && merged[kind] !== theirs[kind]) {
      next[kind] = JSON.stringify({
        ...othersThan(parse<ByAgent>(values[kind], {}), LOCAL),
        ...parse<ByAgent>(merged[kind], {})
      })
    }
  }

  if (merged[SECTIONS] && merged[SECTIONS] !== theirs[SECTIONS]) {
    next[SECTIONS] = merged[SECTIONS]
  }

  const keys = Object.keys(next)

  // `bases` lets the store merge with a write that landed since it was read.
  return keys.length > 0 ? { bases: Object.fromEntries(keys.map(key => [key, values[key] ?? null])), values: next } : null
}

/** Drop the order kept here for a connection's agents. The sections' order also serves the other machines. */
function forget(connectionId: string): void {
  const { [connectionId]: _agents, ...agents } = $portalAgentOrderByMachine.get()

  $portalAgentOrderByMachine.set(agents)

  for (const kind of PER_AGENT_KINDS) {
    const { get, set } = PER_AGENT[kind]
    set(othersThan(get(), connectionId))
  }
}

async function syncOne(connectionId: string): Promise<void> {
  const api = window.hermesDesktop?.api

  if (!api) {
    return
  }

  // `passive`: never wakes a sleeping machine or raises a sign-in.
  const target = { connectionId, passive: true, path: PATH, timeoutMs: TIMEOUT_MS }
  const { orderAccount: account, values } = await api<UiPreferencesSnapshot>(target)

  // An older machine has one order for every account that signs in there: never touch that one.
  if (!account) {
    return
  }

  const base = $common.get()[connectionId]

  // Connected with another account since: what is here is that one's order, not this one's.
  const changed = base?.account !== undefined && base.account !== account

  if (changed) {
    forget(connectionId)
  }

  // Read after the request: a move made while it was under way is part of this side.
  const { [SECTIONS]: sections, ...own } = mineFor(connectionId)
  const mine: Common = changed || !sections ? own : { ...own, [SECTIONS]: sections }
  const theirs = theirsIn(values)
  const merged = { ...merge(changed ? undefined : base, theirs, mine), account }
  const write = writeFor(values, theirs, merged)

  adopt(connectionId, merged, mine)

  if (write) {
    await api({ ...target, body: write, method: 'PATCH' })
  }

  // Only now: a write that failed stays a change of this side and is tried again.
  if (JSON.stringify($common.get()[connectionId]) !== JSON.stringify(merged)) {
    $common.set({ ...$common.get(), [connectionId]: merged })
  }
}

/** Follow the remote machines' order while the switch is on. An older or SSH machine has no such
 *  store (404) and one that is off does not answer: both are simply tried again later. */
export function startGatewaySidebarOrder(): () => void {
  let running: null | Promise<unknown> = null
  let again = false
  let timer: null | ReturnType<typeof setTimeout> = null

  const run = (): void => {
    if (!$followGatewayOrder.get() || document.visibilityState === 'hidden') {
      return
    }

    if (running) {
      again = true

      return
    }

    const remote = ($connectionsRegistry.get()?.connections ?? []).filter(sharesSidebarOrder)

    // One after another: they share the order of the sections.
    running = remote
      .reduce((before, row) => before.then(() => syncOne(row.id)).catch(() => undefined), Promise.resolve())
      .finally(() => {
        running = null

        if (again) {
          again = false
          run()
        }
      })
  }

  const soon = (): void => {
    if (timer !== null) {
      clearTimeout(timer)
    }

    timer = setTimeout(run, CHANGE_DELAY_MS)
  }

  const sources: ReadableAtom<unknown>[] = [
    $followGatewayOrder,
    $connectionsRegistry,
    $portalAgentChatOrder,
    $portalAgentOrderByMachine,
    $portalProjectOrderByAgent,
    $portalSectionOrder
  ]

  const stops = sources.map(source => source.listen(soon))

  // Switched on again later, the order on the machine counts as on first contact.
  stops.push(
    $followGatewayOrder.listen(follows => {
      if (!follows) {
        $common.set(
          Object.fromEntries(Object.entries($common.get()).map(([id, { account }]) => [id, account ? { account } : {}]))
        )
      }
    })
  )

  const poll = setInterval(run, POLL_MS)
  window.addEventListener('focus', soon)
  document.addEventListener('visibilitychange', soon)
  soon()

  return () => {
    stops.forEach(stop => stop())
    clearInterval(poll)
    window.removeEventListener('focus', soon)
    document.removeEventListener('visibilitychange', soon)

    if (timer !== null) {
      clearTimeout(timer)
    }
  }
}
