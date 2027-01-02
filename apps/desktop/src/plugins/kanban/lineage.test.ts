import { describe, expect, it } from 'vitest'

import { buildLineageMap, groupColumnTasks, lineageColorFor } from './lineage'
import type { KanbanTask } from './types'

function task(id: string, createdAt: number, links?: KanbanTask['links']): KanbanTask {
  return { created_at: createdAt, id, links, status: 'todo', title: id }
}

describe('lineage grouping', () => {
  it('groups a task and all transitive descendants under the topmost root', () => {
    const tasks = [
      task('a', 1, { children: ['b'], parents: [] }),
      task('b', 2, { children: ['c'], parents: ['a'] }),
      task('c', 3, { children: [], parents: ['b'] }),
      task('solo', 4)
    ]

    const map = buildLineageMap(tasks)

    expect(map).not.toBeNull()
    expect(map?.get('a')).toMatchObject({ key: 'a', rootId: 'a', rootTitle: 'a', size: 3 })
    expect(map?.get('b')).toEqual(map?.get('a'))
    expect(map?.get('c')).toEqual(map?.get('a'))
    expect(map?.has('solo')).toBe(false)
  })

  it('keeps separate lineages distinct and ignores off-board links', () => {
    const tasks = [
      task('a', 1, { children: ['b'], parents: ['ghost'] }),
      task('b', 2, { children: [], parents: ['a'] }),
      task('x', 3, { children: ['y'], parents: [] }),
      task('y', 4, { children: [], parents: ['x'] })
    ]

    const map = buildLineageMap(tasks)

    expect(map?.get('a')?.size).toBe(2)
    expect(map?.get('x')?.size).toBe(2)
    expect(map?.get('a')?.color).not.toBe(map?.get('x')?.color)
    expect(map?.get('a')?.color).toBe(lineageColorFor(0))
    expect(map?.get('x')?.color).toBe(lineageColorFor(1))
  })

  it('falls back to the oldest member when a cycle has no topmost root', () => {
    const tasks = [
      task('a', 2, { children: ['b'], parents: ['b'] }),
      task('b', 1, { children: ['a'], parents: ['a'] })
    ]

    const map = buildLineageMap(tasks)

    expect(map?.get('a')?.key).toBe('b')
    expect(map?.get('b')?.key).toBe('b')
  })

  it('returns null when no card belongs to a multi-card lineage', () => {
    expect(buildLineageMap([task('a', 1), task('b', 2)])).toBeNull()
  })

  it('pulls scattered lineage cards together without reordering standalone cards', () => {
    const tasks = [
      task('a', 1, { children: ['c'], parents: [] }),
      task('solo', 2),
      task('c', 3, { children: [], parents: ['a'] }),
      task('b', 4, { children: ['d'], parents: [] }),
      task('d', 5, { children: [], parents: ['b'] })
    ]

    const groups = groupColumnTasks(tasks, buildLineageMap(tasks))

    expect(groups.map(group => group.tasks.map(item => item.id))).toEqual([
      ['a', 'c'],
      ['solo'],
      ['b', 'd']
    ])
    expect(groups[0].lineage?.key).toBe('a')
    expect(groups[1].lineage).toBeNull()
    expect(groups[2].lineage?.key).toBe('b')
  })

  it('groups compact board cards, which carry only the drawn fields plus links', () => {
    // `GET /board?cards=compact` sends what a card draws (id/title/status/links),
    // not the full task record; grouping must not depend on any other field.
    const compact = (id: string, links: KanbanTask['links']): KanbanTask => ({
      id,
      links,
      status: 'todo',
      title: id
    })
    const cards = [
      compact('root', { children: ['mid'], parents: [] }),
      compact('solo', { children: [], parents: [] }),
      compact('mid', { children: ['leaf'], parents: ['root'] }),
      compact('leaf', { children: [], parents: ['mid'] })
    ]

    const map = buildLineageMap(cards)

    expect(map?.get('root')).toMatchObject({ key: 'root', rootId: 'root', rootTitle: 'root', size: 3 })
    expect(map?.get('leaf')).toEqual(map?.get('root'))
    expect(map?.has('solo')).toBe(false)

    const groups = groupColumnTasks(cards, map)

    expect(groups.map(group => group.tasks.map(item => item.id))).toEqual([
      ['root', 'mid', 'leaf'],
      ['solo']
    ])
    expect(groups[0].lineage?.key).toBe('root')
    expect(groups[1].lineage).toBeNull()
  })
})
