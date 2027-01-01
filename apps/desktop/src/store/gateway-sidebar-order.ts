import { type ReadableAtom } from 'nanostores'

import type { DesktopConnectionKind } from '@/global'
import { Codecs, persistentAtom } from '@/lib/persisted'
import type { UiPreferencesSnapshot, UiPreferencesWrite } from '@/lib/ui-preferences/sync'

import { rebaseWrite } from '../../../shared/src/ui-preferences-merge'

import { agentSidebarKey } from './agent-sidebar-preferences'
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

type Lists = Record<string, string[]>
/** An order as written in the store; `account` with what both sides had last, per connection. */
type Common = Partial<Record<'account' | typeof AGENTS | typeof PROJECTS | typeof SECTIONS, string>>

const $common = persistentAtom<Record<string, Common>>('hermes.desktop.portalSidebar.gatewayOrderBase.v1', {})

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

const ownProjects = (all: Lists, from: string, to: string): Lists =>
  Object.fromEntries(
    Object.entries(all).flatMap(([key, ids]) => {
      const mine = rekey(key, from, to)

      return mine ? [[mine, ids]] : []
    })
  )

/** This client's order for `connectionId`, as that machine's own store writes it. */
function mineFor(connectionId: string): Common {
  const agents = $portalAgentOrderByMachine.get()[connectionId]
  const projects = ownProjects($portalProjectOrderByAgent.get(), connectionId, LOCAL)
  const sections = $portalSectionOrder.get()

  return {
    ...(agents ? { [AGENTS]: JSON.stringify(rekeyAll(agents, connectionId, LOCAL)) } : {}),
    ...(Object.keys(projects).length > 0 ? { [PROJECTS]: JSON.stringify(projects) } : {}),
    ...(sections.length > 0 ? { [SECTIONS]: JSON.stringify(sections) } : {})
  }
}

/** The same out of the remote machine's store. */
function theirsIn(values: UiPreferencesSnapshot['values']): Common {
  const agents = parse<Lists>(values[AGENTS], {})[LOCAL]
  const projects = ownProjects(parse<Lists>(values[PROJECTS], {}), LOCAL, LOCAL)
  const sections = parse<string[]>(values[SECTIONS], [])

  return {
    ...(agents ? { [AGENTS]: JSON.stringify(agents) } : {}),
    ...(Object.keys(projects).length > 0 ? { [PROJECTS]: JSON.stringify(projects) } : {}),
    ...(sections.length > 0 ? { [SECTIONS]: JSON.stringify(sections) } : {})
  }
}

/** Both sides merged. On first contact the order already on the machine counts. */
function merge(base: Common | undefined, theirs: Common, mine: Common): Common {
  const merged: Common = {}

  for (const key of [AGENTS, PROJECTS, SECTIONS] as const) {
    const remote = theirs[key]
    const local = mine[key]
    const last = base?.[key]
    let value = remote ?? local

    if (remote !== undefined && local !== undefined && last !== undefined) {
      value = rebaseWrite(last, remote, local) ?? undefined
    }

    if (value) {
      merged[key] = value
    }
  }

  return merged
}

function adopt(connectionId: string, merged: Common, mine: Common): void {
  if (merged[AGENTS] && merged[AGENTS] !== mine[AGENTS]) {
    const agents = rekeyAll(parse<string[]>(merged[AGENTS], []), LOCAL, connectionId)
    $portalAgentOrderByMachine.set({ ...$portalAgentOrderByMachine.get(), [connectionId]: agents })
  }

  if (merged[PROJECTS] && merged[PROJECTS] !== mine[PROJECTS]) {
    const others = Object.entries($portalProjectOrderByAgent.get()).filter(([key]) => !rekey(key, connectionId, LOCAL))
    const own = ownProjects(parse<Lists>(merged[PROJECTS], {}), LOCAL, connectionId)
    $portalProjectOrderByAgent.set({ ...Object.fromEntries(others), ...own })
  }

  if (merged[SECTIONS] && merged[SECTIONS] !== mine[SECTIONS]) {
    $portalSectionOrder.set(parse<string[]>(merged[SECTIONS], []))
  }
}

/** The write that brings the remote store to `merged`, or null when it has all of it. */
function writeFor(values: UiPreferencesSnapshot['values'], theirs: Common, merged: Common): null | UiPreferencesWrite {
  const next: Record<string, string> = {}

  if (merged[AGENTS] && merged[AGENTS] !== theirs[AGENTS]) {
    next[AGENTS] = JSON.stringify({ ...parse<Lists>(values[AGENTS], {}), [LOCAL]: parse<string[]>(merged[AGENTS], []) })
  }

  if (merged[PROJECTS] && merged[PROJECTS] !== theirs[PROJECTS]) {
    const others = Object.entries(parse<Lists>(values[PROJECTS], {})).filter(([key]) => !rekey(key, LOCAL, LOCAL))
    next[PROJECTS] = JSON.stringify({ ...Object.fromEntries(others), ...parse<Lists>(merged[PROJECTS], {}) })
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
  const projects = Object.entries($portalProjectOrderByAgent.get()).filter(([key]) => !rekey(key, connectionId, LOCAL))

  $portalAgentOrderByMachine.set(agents)
  $portalProjectOrderByAgent.set(Object.fromEntries(projects))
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
