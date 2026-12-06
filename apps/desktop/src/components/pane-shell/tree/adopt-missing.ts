import {
  allPaneIds,
  anchorsFirst,
  type DropPosition,
  findGroupOfPane,
  groupLeafIds,
  type GroupNode,
  insertAtGroup,
  type LayoutNode
} from './model'

export interface AdoptPaneHint {
  dock?: { pane: string; pos: DropPosition; before?: null | string }
  placement?: string
}

interface AdoptTarget {
  before?: null | string
  groupId: string
  pos: DropPosition
}

const edgeForPlacement = (placement?: string): DropPosition =>
  placement === 'left' || placement === 'right' || placement === 'bottom' ? placement : 'center'

const allowsGroup = (group: GroupNode | null, allowSessions: boolean): group is GroupNode =>
  group !== null && (allowSessions || !group.panes.includes('sessions'))

function findSiblingTarget(
  next: LayoutNode,
  source: LayoutNode,
  have: ReadonlySet<string>,
  paneId: string,
  allowSessions: boolean
): AdoptTarget | null {
  const sourceGroup = findGroupOfPane(source, paneId)

  if (!sourceGroup) {
    return null
  }

  for (const sibling of sourceGroup.panes) {
    if (!have.has(sibling)) {
      continue
    }

    const group = findGroupOfPane(next, sibling)

    if (allowsGroup(group, allowSessions)) {
      return { groupId: group.id, pos: 'center' }
    }
  }

  return null
}

function findDockTarget(
  next: LayoutNode,
  have: ReadonlySet<string>,
  hint: AdoptPaneHint | undefined,
  allowSessions: boolean
): AdoptTarget | null {
  const dock = hint?.dock

  if (!dock || !have.has(dock.pane)) {
    return null
  }

  const anchor = findGroupOfPane(next, dock.pane)

  if (!anchor) {
    return null
  }

  if (!allowSessions && dock.pos === 'center' && anchor.panes.includes('sessions')) {
    return null
  }

  return { before: dock.before ?? null, groupId: anchor.id, pos: dock.pos }
}

function findPlacementTarget(
  next: LayoutNode,
  paneId: string,
  placement: string | undefined,
  hintOf: (id: string) => AdoptPaneHint | undefined,
  allowSessions: boolean
): AdoptTarget | null {
  if (!placement) {
    return null
  }

  for (const id of allPaneIds(next)) {
    if (id === paneId || hintOf(id)?.placement !== placement) {
      continue
    }

    const group = findGroupOfPane(next, id)

    if (allowsGroup(group, allowSessions)) {
      return { groupId: group.id, pos: 'center' }
    }
  }

  return null
}

function findFallbackTarget(next: LayoutNode, placement: string | undefined, allowSessions: boolean): AdoptTarget | null {
  const mainGroup = findGroupOfPane(next, 'workspace')

  if (mainGroup) {
    return { groupId: mainGroup.id, pos: edgeForPlacement(placement) }
  }

  const sessionsGroupId = findGroupOfPane(next, 'sessions')?.id
  const leaves = groupLeafIds(next)
  const targetId = allowSessions ? leaves[0] : (leaves.find(id => id !== sessionsGroupId) ?? leaves[0])

  return targetId ? { groupId: targetId, pos: 'center' } : null
}

export function adoptMissingPanesFromSource(
  target: LayoutNode,
  source: LayoutNode,
  hintOf: (paneId: string) => AdoptPaneHint | undefined,
  skip?: ReadonlySet<string>
): LayoutNode {
  const have = new Set(allPaneIds(target))
  const missing = allPaneIds(source).filter(id => !have.has(id) && !skip?.has(id))

  if (missing.length === 0) {
    return target
  }

  const ordered = anchorsFirst(
    missing.map(id => ({ id })),
    id => hintOf(id)?.dock?.pane
  ).map(item => item.id)

  let next = target

  for (const paneId of ordered) {
    if (have.has(paneId)) {
      continue
    }

    const hint = hintOf(paneId)
    const placement = hint?.placement
    const allowSessions = placement === 'left'
    const landing =
      findSiblingTarget(next, source, have, paneId, allowSessions) ??
      findDockTarget(next, have, hint, allowSessions) ??
      findPlacementTarget(next, paneId, placement, hintOf, allowSessions) ??
      findFallbackTarget(next, placement, allowSessions)

    if (landing) {
      next = insertAtGroup(next, landing.groupId, paneId, landing.pos, landing.before ?? null, false) ?? next
      have.add(paneId)
    }
  }

  return next
}
