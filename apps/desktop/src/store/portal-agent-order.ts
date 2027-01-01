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
const SECTION_ORDER_STORAGE_KEY = 'hermes.desktop.portalSidebar.sectionOrder.v1'

// Every order here is shared by the windows and browsers of this machine, so an
// empty list is stored, not removed (see LATE_SHARED_KEYS).
const sharedOrderCodec = { decode: Codecs.stringArray.decode, encode: (value: string[]) => JSON.stringify(value) }

export const $portalMachineOrder = persistentAtom<string[]>(MACHINE_ORDER_STORAGE_KEY, [], sharedOrderCodec)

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

/** Ids of the user's sections in the order they were arranged. Only the order: the sections
 *  themselves stay with the Bots plugin, which rebuilds them from their members. Empty until
 *  a section is moved. */
export const $portalSectionOrder = persistentAtom<string[]>(SECTION_ORDER_STORAGE_KEY, [], sharedOrderCodec)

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
 *  alphabetical by label. */
export function compareAgentOrder(
  order: readonly string[] | undefined,
  aKey: string,
  bKey: string,
  aLabel: string,
  bLabel: string
): number {
  return compareOrdered(order, aKey, bKey, aLabel, bLabel)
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

/** Persist a reorder of the sections known here, keeping the slots of those only
 *  another client knows. */
export function persistSectionOrder(knownIds: readonly string[], nextKnownIds: readonly string[]): void {
  $portalSectionOrder.set(mergeVisibleOrder($portalSectionOrder.get(), knownIds, nextKnownIds))
}

/** Sections in the stored order; one without a slot keeps its place after them. */
export function sortSections<T extends { id: string }>(sections: readonly T[]): T[] {
  return sortPortalProjects(sections, $portalSectionOrder.get())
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
