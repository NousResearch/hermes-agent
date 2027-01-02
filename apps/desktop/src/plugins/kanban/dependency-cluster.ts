/**
 * The group of a hovered card: its connected
 * group, its ancestors and descendants, and the relation and direction of
 * each edge of the group. Pure: no DOM, no React.
 */
import { buildEdgeIndex, type EdgeIndex } from './dependency-edges'
import type { KanbanEdge } from './types'

export interface DependencyCluster {
  members: Set<string>
  ancestors: Set<string>
  descendants: Set<string>
}

export type EdgeRelation = 'direct' | 'indirect'
export type EdgeDirection = 'upstream' | 'downstream' | 'lateral'

/** Every card reached from `start` over `next`, `start` excluded. The seen set makes a cycle finite. */
function reached(start: string, next: Map<string, string[]>): Set<string> {
  const seen = new Set<string>([start])
  const queue = [start]

  for (const card of queue) {
    for (const link of next.get(card) ?? []) {
      if (!seen.has(link)) {
        seen.add(link)
        queue.push(link)
      }
    }
  }

  seen.delete(start)

  return seen
}

// The caller holds the index of its `edges`: built once per version, not once per hover.
export function dependencyCluster(
  edges: readonly KanbanEdge[],
  id: string,
  index: EdgeIndex = buildEdgeIndex(edges)
): DependencyCluster {
  const { linkedTo, parentsOf, childrenOf } = index

  return {
    members: new Set([id, ...reached(id, linkedTo)]),
    ancestors: reached(id, parentsOf),
    descendants: reached(id, childrenOf)
  }
}

/** Classifies an edge of the group of `id` (both ends in `cluster.members`). */
export function classifyClusterEdge(
  edge: KanbanEdge,
  id: string,
  cluster: DependencyCluster
): { relation: EdgeRelation; direction: EdgeDirection } {
  const relation: EdgeRelation = edge.parent === id || edge.child === id ? 'direct' : 'indirect'
  const upstream = (card: string) => card === id || cluster.ancestors.has(card)
  const downstream = (card: string) => card === id || cluster.descendants.has(card)
  let direction: EdgeDirection = 'lateral'

  if (upstream(edge.parent) && upstream(edge.child)) {
    direction = 'upstream'
  } else if (downstream(edge.parent) && downstream(edge.child)) {
    direction = 'downstream'
  }

  return { relation, direction }
}
