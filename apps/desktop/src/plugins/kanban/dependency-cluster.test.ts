import { describe, expect, it } from 'vitest'

// Assumption: the pure function lives in dependency-cluster.ts, named after this file.
import { dependencyCluster } from './dependency-cluster'
import type { KanbanEdge } from './types'

// Contract. Pure: no DOM, no React.
// The classification of an edge has no function name in the contract yet:
// it is fixed at board level in board-dependency-cluster.test.tsx instead.

const edge = (parent: string, child: string): KanbanEdge => ({ parent, child })
const sortedOf = (set: Set<string>) => [...set].sort()

// Board of the contract: X→A, A→C, B→C, C→D, D→G, B→F. E is linked to nothing.
const FIXTURE: KanbanEdge[] = [edge('X', 'A'), edge('A', 'C'), edge('B', 'C'), edge('C', 'D'), edge('D', 'G'), edge('B', 'F')]

describe('dependencyCluster: group, ancestors and descendants', () => {
  it('returns the whole connected group of C, its ancestors and its descendants', () => {
    const { members, ancestors, descendants } = dependencyCluster(FIXTURE, 'C')

    expect(sortedOf(members), 'the group of C is every card connected to it, link direction ignored').toEqual([
      'A',
      'B',
      'C',
      'D',
      'F',
      'G',
      'X'
    ])
    expect(sortedOf(ancestors), 'the ancestors of C are the cards it is reached from: A, B and X').toEqual(['A', 'B', 'X'])
    expect(sortedOf(descendants), 'the descendants of C are the cards reached from it: D and G').toEqual(['D', 'G'])
  })

  it('makes a card with no link its own group, with no ancestors and no descendants', () => {
    const { members, ancestors, descendants } = dependencyCluster(FIXTURE, 'E')

    expect(sortedOf(members), 'E has no link: its group is E alone').toEqual(['E'])
    expect(sortedOf(ancestors), 'E has no link: it has no ancestor').toEqual([])
    expect(sortedOf(descendants), 'E has no link: it has no descendant').toEqual([])
  })

  it('terminates on a cycle and groups both cards of the cycle', () => {
    const { members } = dependencyCluster([edge('P', 'Q'), edge('Q', 'P')], 'P')

    expect(sortedOf(members), 'a cycle must not loop: P and Q form the whole group').toEqual(['P', 'Q'])
  })
})
