import { Codecs, persistentAtom } from '@/lib/persisted'

// ── Agents sidebar order (HADESK-226) ──────────────────────────────────────
// Machines are ordered globally by their connection id; agents are ordered
// within their machine. Projects are ordered within their agent separately.
// All lists are presentation-only: they never take part in routing or identity,
// so a stale entry for a removed machine/agent/project is harmless (it is
// simply ignored). Keys custom-ordered stay first in that order; every
// machine/agent without an entry alphabetises after them, so a newly added one
// lands at the end until the user moves it. Projects without an entry keep the
// backend's input order until the user reorders them.

/** The key a machine is stored under: `local` for the untagged pool and the
 *  Webapp's one gateway, else the registry connection id. */
export function machineOrderKey(connectionId: null | string | undefined): string {
  const id = (connectionId ?? '').trim()

  return id || 'local'
}

const MACHINE_ORDER_STORAGE_KEY = 'hermes.desktop.portalSidebar.machineOrder.v1'
const AGENT_ORDER_STORAGE_KEY = 'hermes.desktop.portalSidebar.agentOrderByMachine.v1'
const PROJECT_ORDER_STORAGE_KEY = 'hermes.desktop.portalSidebar.projectOrderByAgent.v1'
const AGENT_ORDER_MODE_STORAGE_KEY = 'hermes.desktop.portalSidebar.agentOrderMode.global.v1'

/** How the redesigned Agents list orders rows within a machine. Redesign-only, and global:
 *  classic's Bots pane keeps `sortRosterBots` and does not read this key. */
export const AGENT_ORDER_MODES = ['alphabetic', 'recency', 'manual'] as const
export type AgentOrderMode = (typeof AGENT_ORDER_MODES)[number]

const agentOrderModeCodec = {
  decode: (raw: string): AgentOrderMode | null =>
    AGENT_ORDER_MODES.includes(raw as AgentOrderMode) ? (raw as AgentOrderMode) : null,
  encode: (value: AgentOrderMode | null) => value
}

/** Explicit choice. `null` means the user has never picked: a stored hand order still
 *  presents as manual, and an untouched list presents as alphabetic. */
export const $portalAgentOrderMode = persistentAtom<AgentOrderMode | null>(
  AGENT_ORDER_MODE_STORAGE_KEY,
  null,
  agentOrderModeCodec
)

export const $portalMachineOrder = persistentAtom<string[]>(MACHINE_ORDER_STORAGE_KEY, [], Codecs.stringArray)

const orderByKeyCodec = Codecs.json<Record<string, string[]>>(value => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return {}
  }

  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>)
      .filter((entry): entry is [string, unknown[]] => Array.isArray(entry[1]))
      .map(([machine, keys]): [string, string[]] => [
        machine,
        keys.filter((key): key is string => typeof key === 'string' && key.trim().length > 0)
      ])
      .filter(([, keys]) => keys.length > 0)
  )
})

export const $portalAgentOrderByMachine = persistentAtom<Record<string, string[]>>(
  AGENT_ORDER_STORAGE_KEY,
  {},
  orderByKeyCodec
)

/** Per-agent project order, keyed like `$portalAgentProjects` by `agentSidebarKey`. */
export const $portalProjectOrderByAgent = persistentAtom<Record<string, string[]>>(
  PROJECT_ORDER_STORAGE_KEY,
  {},
  orderByKeyCodec
)

type Direction = -1 | 1

function moveWithinOrder(keys: string[], id: string, delta: Direction): string[] {
  const index = keys.indexOf(id)
  const target = index + delta

  if (index === -1 || target < 0 || target >= keys.length) {
    return keys
  }

  const next = [...keys]
  next.splice(index, 1)
  next.splice(target, 0, id)

  return next
}

function reorderWithinList(keys: string[], fromId: string, toId: string): string[] {
  const from = keys.indexOf(fromId)
  const to = keys.indexOf(toId)

  if (from === -1 || to === -1 || from === to) {
    return keys
  }

  const next = [...keys]
  const [moved] = next.splice(from, 1)
  next.splice(to, 0, moved)

  return next
}

/** Move a machine one slot up (`-1`) or down (`1`); a no-op at either edge. */
export function moveMachineOrder(keys: string[], id: string, delta: Direction): string[] {
  return moveWithinOrder(keys, id, delta)
}

/** Drop a machine on another: `fromId` takes `toId`'s slot (the classic splice
 *  reorder, so a downward drag lands after the target). */
export function reorderMachineList(keys: string[], fromId: string, toId: string): string[] {
  return reorderWithinList(keys, fromId, toId)
}

/** Move one of `machineKey`'s agents a slot up/down. `machineKey` names the
 *  persisted record the caller will write; the movement itself is pure. */
export function moveAgentOrder(_machineKey: string, keys: string[], agentId: string, delta: Direction): string[] {
  return moveWithinOrder(keys, agentId, delta)
}

/** Drop an agent on a sibling of the same machine. */
export function reorderAgentList(_machineKey: string, keys: string[], fromId: string, toId: string): string[] {
  return reorderWithinList(keys, fromId, toId)
}

/** Move one of `agentKey`'s projects a slot up/down. `agentKey` names the
 *  persisted record the caller will write; the movement itself is pure. */
export function moveProjectOrder(_agentKey: string, keys: string[], projectId: string, delta: Direction): string[] {
  return moveWithinOrder(keys, projectId, delta)
}

/** Drop a project on a sibling of the same agent. */
export function reorderProjectList(_agentKey: string, keys: string[], fromId: string, toId: string): string[] {
  return reorderWithinList(keys, fromId, toId)
}

function compareOrdered(
  order: readonly string[] | undefined,
  aKey: string,
  bKey: string,
  aLabel: string,
  bLabel: string
): number {
  const aRank = order?.indexOf(aKey) ?? -1
  const bRank = order?.indexOf(bKey) ?? -1

  if (aRank !== -1 && bRank !== -1) {
    return aRank - bRank
  }

  if (aRank !== -1) {
    return -1
  }

  if (bRank !== -1) {
    return 1
  }

  // Unordered (new) entries alphabetise after the user's order; the key is the
  // tie-break so two equal labels keep a stable order.
  return aLabel.localeCompare(bLabel) || aKey.localeCompare(bKey)
}

/** Sort comparator for machines: custom order first, then alphabetical by the
 *  label the sidebar shows. */
export function compareMachineOrder(
  order: readonly string[] | undefined,
  aKey: string,
  bKey: string,
  aLabel: string,
  bLabel: string
): number {
  return compareOrdered(order, aKey, bKey, aLabel, bLabel)
}

/** Sort comparator for one machine's agents: custom order first, then
 *  alphabetical by label. This is the manual mode. Alphabetic ignores `order`. */
export function compareAgentOrder(
  order: readonly string[] | undefined,
  aKey: string,
  bKey: string,
  aLabel: string,
  bLabel: string
): number {
  return compareOrdered(order, aKey, bKey, aLabel, bLabel)
}

/** Label, then key. The alphabetic mode, and the tie-break for the other two. */
export function compareAgentLabel(aKey: string, bKey: string, aLabel: string, bLabel: string): number {
  return aLabel.localeCompare(bLabel) || aKey.localeCompare(bKey)
}

/** Newer activity first. A missing clock is `0`, so it sorts last. Equal times break on the label.
 *  The number is `rosterActivityMs` (created, else last message). This comparator does not know
 *  which chat a row opens. */
export function compareAgentRecency(
  aKey: string,
  bKey: string,
  aLabel: string,
  bLabel: string,
  aActivity: number,
  bActivity: number
): number {
  return bActivity - aActivity || compareAgentLabel(aKey, bKey, aLabel, bLabel)
}

/** The choice the list should paint. An explicit pick wins. Otherwise a hand order already stored
 *  keeps today's manual-then-alphabetic list, and a list that was never dragged stays alphabetic. */
export function effectiveAgentOrderMode(
  stored: AgentOrderMode | null,
  orderByMachine: Record<string, readonly string[] | undefined>
): AgentOrderMode {
  if (stored) {
    return stored
  }

  for (const keys of Object.values(orderByMachine)) {
    if (keys && keys.length > 0) {
      return 'manual'
    }
  }

  return 'alphabetic'
}

/** One machine's agent comparator for the active mode. Recency ignores the stored hand order
 *  for display; manual is `compareAgentOrder`; alphabetic is the label alone. */
export function compareAgentsByMode(
  mode: AgentOrderMode,
  order: readonly string[] | undefined,
  aKey: string,
  bKey: string,
  aLabel: string,
  bLabel: string,
  aActivity = 0,
  bActivity = 0
): number {
  switch (mode) {
    case 'alphabetic':
      return compareAgentLabel(aKey, bKey, aLabel, bLabel)
    case 'recency':
      return compareAgentRecency(aKey, bKey, aLabel, bLabel, aActivity, bActivity)
    case 'manual':
      return compareAgentOrder(order, aKey, bKey, aLabel, bLabel)
  }
}

/** Projects in the user's stored order. Unlike agents, projects keep the input
 *  order until the user reorders them (that is the backend's order), and a
 *  newly synced project with no stored slot lands after the ordered ones.
 *  Stale ids for deleted projects are ignored. */
export function sortPortalProjects<T extends { id: string }>(
  projects: readonly T[],
  order: readonly string[] | undefined
): T[] {
  if (!order || order.length === 0) {
    return [...projects]
  }

  const rank = new Map<string, number>()

  for (const [index, id] of order.entries()) {
    if (!rank.has(id)) {
      rank.set(id, index)
    }
  }

  return projects
    .map((project, index) => ({ index, project, rank: rank.get(project.id) }))
    .sort((a, b) => {
      if (a.rank !== undefined && b.rank !== undefined) {
        return a.rank - b.rank
      }

      if (a.rank !== undefined) {
        return -1
      }

      if (b.rank !== undefined) {
        return 1
      }

      return a.index - b.index
    })
    .map(({ project }) => project)
}

/** Splice a reordered visible subset back into the stored list, keeping every
 *  filtered-out entry in its original slot. */
function mergeVisibleOrder(
  current: readonly string[],
  visibleKeys: readonly string[],
  nextVisibleKeys: readonly string[]
): string[] {
  const all = [...current, ...visibleKeys.filter(key => !current.includes(key))]

  if (nextVisibleKeys.length === all.length) {
    return [...nextVisibleKeys]
  }

  const visible = new Set(nextVisibleKeys)
  let index = 0

  return all.map(key => (visible.has(key) ? (nextVisibleKeys[index++] ?? key) : key))
}

/** Persist a reorder of the visible machines without dropping the stored slots
 *  of machines a search has filtered out. */
export function persistMachineOrder(visibleKeys: readonly string[], nextVisibleKeys: readonly string[]): void {
  $portalMachineOrder.set(mergeVisibleOrder($portalMachineOrder.get(), visibleKeys, nextVisibleKeys))
}

/** Persist a reorder of one machine's visible agents, keeping filtered-out
 *  siblings in their stored slots. */
export function persistAgentOrder(
  machineKey: string,
  visibleKeys: readonly string[],
  nextVisibleKeys: readonly string[]
): void {
  const all = $portalAgentOrderByMachine.get()
  const current = all[machineKey] ?? []

  $portalAgentOrderByMachine.set({
    ...all,
    [machineKey]: mergeVisibleOrder(current, visibleKeys, nextVisibleKeys)
  })
}

/** A drag or Move up / Move down on the Agents list. Writes the on-screen sibling order and
 *  switches to manual in the same turn, so the next paint does not sort by the mode being left. */
export function commitAgentReorder(
  machineKey: string,
  visibleKeys: readonly string[],
  nextVisibleKeys: readonly string[]
): void {
  if (nextVisibleKeys === visibleKeys) {
    return
  }

  persistAgentOrder(machineKey, visibleKeys, nextVisibleKeys)
  $portalAgentOrderMode.set('manual')
}

/** Persist a reorder of one agent's visible projects, keeping filtered-out
 *  siblings in their stored slots. */
export function persistProjectOrder(
  agentKey: string,
  visibleKeys: readonly string[],
  nextVisibleKeys: readonly string[]
): void {
  const all = $portalProjectOrderByAgent.get()
  const current = all[agentKey] ?? []

  $portalProjectOrderByAgent.set({
    ...all,
    [agentKey]: mergeVisibleOrder(current, visibleKeys, nextVisibleKeys)
  })
}

/** Move one agent's project order to `to`, or drop it when `to` is absent. */
export function rekeyPortalProjectOrder(from: string, to?: string): void {
  const record = $portalProjectOrderByAgent.get()

  if (!Object.hasOwn(record, from)) {
    return
  }

  const { [from]: value, ...rest } = record
  $portalProjectOrderByAgent.set(to === undefined ? rest : { ...rest, [to]: value })
}

/** Forget an agent's project order when the agent itself is gone. */
export function dropPortalProjectOrder(agentKey: string): void {
  rekeyPortalProjectOrder(agentKey)
}
