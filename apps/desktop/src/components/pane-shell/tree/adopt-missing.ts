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

export interface AdoptTarget {
  anchorPaneId?: string
  before?: null | string
  groupId: string
  pos: DropPosition
}

export interface ResolveAdoptTargetOptions {
  defaultPlacement?: string
  fallbackToAnyLeaf?: boolean
  have?: ReadonlySet<string>
  mainPaneId?: string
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
      return { anchorPaneId: sibling, groupId: group.id, pos: 'center' }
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

  return { anchorPaneId: dock.pane, before: dock.before ?? null, groupId: anchor.id, pos: dock.pos }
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
      return { anchorPaneId: id, groupId: group.id, pos: 'center' }
    }
  }

  return null
}

function findFallbackTarget(
  next: LayoutNode,
  placement: string | undefined,
  allowSessions: boolean,
  mainPaneId: string | undefined,
  fallbackToAnyLeaf: boolean
): AdoptTarget | null {
  const edge = edgeForPlacement(placement)
  const mainGroup = mainPaneId ? findGroupOfPane(next, mainPaneId) : null

  if (mainGroup && mainPaneId) {
    const pos = !allowSessions && mainGroup.panes.includes('sessions') && edge === 'center' ? 'right' : edge

    return { anchorPaneId: mainPaneId, groupId: mainGroup.id, pos }
  }

  if (!fallbackToAnyLeaf) {
    return null
  }

  const sessionsGroupId = findGroupOfPane(next, 'sessions')?.id
  const leaves = groupLeafIds(next)
  const targetId = allowSessions ? leaves[0] : (leaves.find(id => id !== sessionsGroupId) ?? leaves[0])

  if (!targetId) {
    return null
  }

  const pos = !allowSessions && targetId === sessionsGroupId ? (edge === 'center' ? 'right' : edge) : 'center'

  return { groupId: targetId, pos }
}

/** Shared target-selection policy for adopting a missing pane into `next`:
 *  declared dock anchor → matching placement group → main/leaf fallback,
 *  keeping non-left panes out of `sessions`. */
export function resolveAdoptTarget(
  next: LayoutNode,
  paneId: string,
  hintOf: (id: string) => AdoptPaneHint | undefined,
  options: ResolveAdoptTargetOptions = {}
): AdoptTarget | null {
  const hint = hintOf(paneId)
  const placement = hint?.placement ?? options.defaultPlacement
  const allowSessions = placement === 'left'
  const have = options.have ?? new Set(allPaneIds(next))

  return (
    findDockTarget(next, have, hint, allowSessions) ??
    findPlacementTarget(next, paneId, placement, hintOf, allowSessions) ??
    findFallbackTarget(next, placement, allowSessions, options.mainPaneId, options.fallbackToAnyLeaf ?? false)
  )
}

export interface AdoptMissingOptions {
  mainPaneId?: string
  preserveSingleGroup?: boolean
}

export function adoptMissingPanesFromSource(
  target: LayoutNode,
  source: LayoutNode,
  hintOf: (paneId: string) => AdoptPaneHint | undefined,
  skip?: ReadonlySet<string>,
  options: AdoptMissingOptions = {}
): LayoutNode {
  const mainPaneId = options.mainPaneId ?? 'workspace'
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

  // Explicit solo presets (onboarding DEMO_TREE) intentionally keep one single
  // group with every other pane stacked behind it; do not rebuild side columns.
  if (options.preserveSingleGroup && target.type === 'group') {
    for (const paneId of ordered) {
      if (have.has(paneId)) {
        continue
      }

      next = insertAtGroup(next, target.id, paneId, 'center', null, false) ?? next
      have.add(paneId)
    }

    return next
  }

  for (const paneId of ordered) {
    if (have.has(paneId)) {
      continue
    }

    const allowSessions = hintOf(paneId)?.placement === 'left'
    const landing =
      findSiblingTarget(next, source, have, paneId, allowSessions) ??
      resolveAdoptTarget(next, paneId, hintOf, { fallbackToAnyLeaf: true, have, mainPaneId })

    if (landing) {
      next = insertAtGroup(next, landing.groupId, paneId, landing.pos, landing.before ?? null, false) ?? next
      have.add(paneId)
    }
  }

  return next
}
