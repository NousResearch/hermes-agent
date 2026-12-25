/**
 * Lineage grouping for kanban cards.
 *
 * A task graph can fan out into many derived tasks. The board groups every
 * connected component (task + all tasks derived from it, transitively) into
 * one colour-coded band so related cards read as a unit instead of being
 * scattered across a column.
 *
 * Pure data helpers only — rendering lives in board.tsx.
 */

import type { KanbanTask } from './types'

export interface LineageInfo {
  /** Stable group identifier: the root task id. */
  key: string
  rootId: string
  rootTitle: string
  /** CSS colour for the band, dot and border. */
  color: string
  /** Total cards in the lineage across the whole board. */
  size: number
}

export interface ColumnGroup {
  key: string
  lineage: LineageInfo | null
  tasks: KanbanTask[]
}

/** Golden-angle hue rotation keeps adjacent groups visually distinct. */
export function lineageColorFor(index: number): string {
  return `hsl(${Math.round((index * 137.508 + 18) % 360)} 62% 58%)`
}

function createdAt(task: KanbanTask): number {
  const value = Number(task.created_at ?? 0)

  return Number.isFinite(value) ? value : 0
}

/**
 * Union-find over the board's linked tasks. Components of size 1 are not a
 * lineage. The root is the topmost ancestor in the component (a member with
 * no linked parent on this board); ties and cycles fall back to the oldest
 * task, then the lowest id.
 */
export function buildLineageMap(tasks: readonly KanbanTask[]): Map<string, LineageInfo> | null {
  const byId = new Map<string, KanbanTask>()

  for (const task of tasks) {
    byId.set(task.id, task)
  }

  if (byId.size < 2) {
    return null
  }

  const parent = new Map<string, string>()

  for (const id of byId.keys()) {
    parent.set(id, id)
  }

  const find = (id: string): string => {
    let root = id

    while (parent.get(root) !== root) {
      root = parent.get(root) as string
    }

    let cursor = id

    while (cursor !== root) {
      const next = parent.get(cursor) as string
      parent.set(cursor, root)
      cursor = next
    }

    return root
  }

  const union = (a: string, b: string) => {
    if (!byId.has(a) || !byId.has(b)) {
      return
    }

    const rootA = find(a)
    const rootB = find(b)

    if (rootA !== rootB) {
      parent.set(rootB, rootA)
    }
  }

  for (const task of byId.values()) {
    for (const parentId of task.links?.parents ?? []) {
      union(parentId, task.id)
    }

    for (const childId of task.links?.children ?? []) {
      union(task.id, childId)
    }
  }

  const components = new Map<string, KanbanTask[]>()

  for (const task of byId.values()) {
    const root = find(task.id)
    const members = components.get(root) ?? []
    members.push(task)
    components.set(root, members)
  }

  const groups: Array<{ members: KanbanTask[]; root: KanbanTask }> = []

  for (const members of components.values()) {
    if (members.length < 2) {
      continue
    }

    const candidates = members.filter(task => !(task.links?.parents ?? []).some(id => byId.has(id) && id !== task.id))
    const pool = candidates.length > 0 ? candidates : members
    const root = pool
      .slice()
      .sort((a, b) => createdAt(a) - createdAt(b) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))[0]

    groups.push({ members, root })
  }

  if (groups.length === 0) {
    return null
  }

  groups.sort((a, b) => createdAt(a.root) - createdAt(b.root) || (a.root.id < b.root.id ? -1 : a.root.id > b.root.id ? 1 : 0))

  const map = new Map<string, LineageInfo>()

  groups.forEach(({ members, root }, index) => {
    const info: LineageInfo = {
      key: root.id,
      rootId: root.id,
      rootTitle: root.title || root.id,
      color: lineageColorFor(index),
      size: members.length
    }

    for (const task of members) {
      map.set(task.id, info)
    }
  })

  return map.size > 0 ? map : null
}

/**
 * Collapse a column's cards into groups. Cards of the same lineage are
 * gathered at the first appearance of the group so they stay contiguous;
 * standalone cards keep their position and order.
 */
export function groupColumnTasks(
  tasks: readonly KanbanTask[],
  lineageByTask: ReadonlyMap<string, LineageInfo> | null
): ColumnGroup[] {
  if (!lineageByTask || lineageByTask.size === 0) {
    return tasks.map(task => ({ key: `task:${task.id}`, lineage: null, tasks: [task] }))
  }

  const groups: ColumnGroup[] = []
  const byLineage = new Map<string, ColumnGroup>()

  for (const task of tasks) {
    const lineage = lineageByTask.get(task.id) ?? null

    if (!lineage) {
      groups.push({ key: `task:${task.id}`, lineage: null, tasks: [task] })
      continue
    }

    let group = byLineage.get(lineage.key)

    if (!group) {
      group = { key: `lineage:${lineage.key}`, lineage, tasks: [] }
      byLineage.set(lineage.key, group)
      groups.push(group)
    }

    group.tasks.push(task)
  }

  return groups
}
