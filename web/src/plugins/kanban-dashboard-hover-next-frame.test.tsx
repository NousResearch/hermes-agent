// @vitest-environment jsdom
/**
 * Contract (dashboard): hover edges on the next animation frame, isolated render, live data.
 *
 * On the real plugin bundle (`plugins/kanban/dashboard/dist/index.js`,
 * through the shared harness). The performance budget is measured separately, not here.
 *
 * Mechanisms: the animation frame is simulated (`nextFrame`, no wall clock); the render count comes
 * from the harness wrapper of `React.createElement` (`renders`); the layout is stubbed (`getBoundingClientRect`).
 * Nothing in the plugin is mocked.
 */
import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { boardFixture, EDGES, installKanbanHarness, RECTS, renders, resetRenders } from './kanban-dashboard-harness'

const h = installKanbanHarness()
const { nextFrame } = h

const allTasks = () => boardFixture().columns.flatMap(column => column.tasks)
const taskOf = (id: string) => {
  const task = allTasks().find(t => t.id === id)
  if (!task) throw new Error(`fixture has no task ${id}`)
  return task
}

// board: the A–E fixture plus 16 unlinked cards, so 21 cards are rendered.
const crowdedBoard = () => {
  const base = boardFixture()
  const extra = Array.from({ length: 16 }, (_, i) => ({ ...taskOf('t_e'), id: `t_x${i}`, title: `Extra ${i}` }))
  return { ...base, columns: base.columns.map((c, i) => (i === 0 ? { ...c, tasks: [...c.tasks, ...extra] } : c)) }
}

// C moved to a fourth column, 'done', to the right of the board: its geometry changes with its column.
const MOVED_C = { left: 600, top: 10, right: 700, bottom: 60 }
const movedBoard = () => {
  const base = boardFixture()
  return {
    ...base,
    columns: [
      { name: 'ready', tasks: [taskOf('t_a'), taskOf('t_b'), taskOf('t_e')] },
      { name: 'review', tasks: [taskOf('t_d')] },
      { name: 'done', tasks: [{ ...taskOf('t_c'), status: 'done' }] }
    ]
  }
}

const cardIds = () => [...document.querySelectorAll<HTMLElement>('[data-task-id]')].map(el => el.dataset.taskId)
const scopeToggle = () => document.querySelector<HTMLButtonElement>('[data-kanban-edges-scope]')
const pinnedId = () => document.querySelector<HTMLElement>('[data-pinned="true"]')?.getAttribute('data-task-id') ?? null
const pathD = (parent: string, child: string) =>
  document.querySelector<SVGPathElement>(`path[data-parent="${parent}"][data-child="${child}"]`)?.getAttribute('d') ?? ''
const sumOf = (counts: Record<string, number>) => Object.values(counts).reduce((sum, n) => sum + n, 0)

describe('kanban dashboard plugin: edges on the next animation frame', () => {
  it('hovering C draws no edge before the frame, then the three direct edges on that frame, E dimmed', async () => {
    await h.renderPlugin()

    h.hover('t_c')
    expect(h.pathPairs(), 'before the next animation frame no edge may be drawn').toEqual([])

    nextFrame()
    expect(h.pathPairs(), 'after one frame, with no other time advanced: A>C, B>C and C>D are drawn').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(h.dimmedIds(), 'after one frame, the dimming matches: E is the only card outside C, A, B, D').toEqual(['t_e'])
  })

  it('entering A, leaving it and entering C in one frame draws only the cluster of C, in one layer update', async () => {
    await h.renderPlugin()
    resetRenders()

    h.hover('t_a')
    h.leave('t_a')
    h.hover('t_c')
    expect(h.pathPairs(), 'inside the frame no edge is drawn yet').toEqual([])

    nextFrame()
    expect(h.pathPairs(), 'after the frame only the cluster of C is drawn: A>C, B>C and C>D').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(
      renders.layer,
      'the three events of the frame cost one layer update, not one per event: at most one state commit and one geometry commit'
    ).toBeLessThanOrEqual(2)
  })

  it('leaving and re-entering the same card in one frame keeps the edges, with no return to zero', async () => {
    await h.renderPlugin()
    h.hover('t_c')
    nextFrame()
    expect(h.pathPairs()).toHaveLength(3)

    h.leave('t_c')
    h.hover('t_c')

    expect(h.pathPairs(), 'leave then enter on C inside one frame: the three edges stay, no flicker to zero').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
  })
})

describe('kanban dashboard plugin: isolated render, dimming written in the DOM', () => {
  it('hover, leave, hover of another card and a scope change re-render no card on a 21-card board', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    expect(cardIds().length, 'the board holds at least 20 cards').toBeGreaterThanOrEqual(20)
    resetRenders()

    h.hover('t_c')
    nextFrame()
    h.leave('t_c')
    h.hover('t_a')
    nextFrame()
    act(() => {
      scopeToggle()!.click()
    })
    nextFrame()

    expect(renders.cards, 'no TaskCard may re-render on hover, leave or scope change; the board page is not in this count').toEqual({})
  })

  it('pressing P re-renders at most the two cards whose pin changes, and pins the hovered C', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    h.hover('t_c')
    nextFrame()
    resetRenders()

    h.pressKey('p')
    nextFrame()

    expect(sumOf(renders.cards), 'pinning C re-renders at most two cards: the previous pin and the new one').toBeLessThanOrEqual(2)
    expect(pinnedId(), 'P pins the hovered card C').toBe('t_c')
  })

  it('data-dimmed is written on the cards exactly outside the scope, without re-rendering any card', async () => {
    await h.renderPlugin()
    resetRenders()

    h.hover('t_c')
    nextFrame()
    expect(h.dimmedIds(), 'data-dimmed="true" sits exactly on E, the only card outside C, A, B, D').toEqual(['t_e'])
    expect(renders.cards, 'the attribute is set by the layer: no card renders for it').toEqual({})

    h.leave('t_c')
    nextFrame()
    expect(h.dimmedIds(), 'after the leave no card carries data-dimmed').toEqual([])
  })
})

describe('kanban dashboard plugin: one measure pass', () => {
  it('during a hover the layer reads the cluster of C once each and never queries the cards of the whole board', async () => {
    await h.renderPlugin()
    h.rectCalls.mockClear()
    const scans = [vi.spyOn(Element.prototype, 'querySelectorAll'), vi.spyOn(Document.prototype, 'querySelectorAll')]
    try {
      h.hover('t_c')
      nextFrame()
      const selectors = scans.flatMap(spy => spy.mock.calls.map(([selector]) => String(selector)))
      expect(
        selectors.filter(selector => selector.includes('data-task-id')),
        'no querySelectorAll over the cards may run between the hover and the end of the frame'
      ).toEqual([])
    } finally {
      scans.forEach(spy => spy.mockRestore())
    }

    const reads = h.rectCalls.mock.calls
      .map(([el]) => el.closest('[data-task-id]')?.getAttribute('data-task-id'))
      .filter((id): id is string => Boolean(id))
    expect(
      [...reads].sort(),
      'the frame measures each card of the cluster of C exactly once, and never E, which is outside it'
    ).toEqual(['t_a', 't_b', 't_c', 't_d'])
  })
})

describe('kanban dashboard plugin: live data, nothing cached at load', () => {
  it('an edge added by a reload is drawn on the next hover of its end', async () => {
    await h.renderPlugin()
    h.setBoard({ ...boardFixture(), edges: [...EDGES, { parent: 't_e', child: 't_d' }] })
    await h.refresh()

    h.hover('t_d')
    nextFrame()

    expect(h.pathPairs(), 'after a reload, hovering D draws its direct edges, including the added E>D').toEqual([
      't_c>t_d',
      't_e>t_d'
    ])
  })

  it('an edge removed by a reload is no longer drawn', async () => {
    await h.renderPlugin()
    h.setBoard({ ...boardFixture(), edges: EDGES.slice(0, 2) })
    await h.refresh()

    h.hover('t_c')
    nextFrame()

    expect(h.pathPairs(), 'after a reload without C>D, hovering C draws only A>C and B>C').toEqual(['t_a>t_c', 't_b>t_c'])
  })

  it('a new linked card appears, and its edge is drawn on the next hover of C', async () => {
    await h.renderPlugin()
    const base = boardFixture()
    const newcomer = { ...taskOf('t_e'), id: 't_f', title: 'Foxtrot new' }
    h.setBoard({
      ...base,
      columns: base.columns.map((c, i) => (i === 0 ? { ...c, tasks: [...c.tasks, newcomer] } : c)),
      edges: [...EDGES, { parent: 't_f', child: 't_c' }]
    })
    h.setRects({ ...RECTS, t_f: { left: 10, top: 220, right: 110, bottom: 270 } })
    await h.refresh()

    h.hover('t_c')
    nextFrame()

    expect(h.pathPairs(), 'the new card F is a parent of C: F>C is drawn with A>C, B>C and C>D').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d',
      't_f>t_c'
    ])
  })

  it('a card that changes column draws its edges from its new position', async () => {
    await h.renderPlugin()
    h.setBoard(movedBoard())
    h.setRects({ ...RECTS, t_c: MOVED_C })
    await h.refresh()

    h.hover('t_c')
    nextFrame()

    // Column index decides the side: C is now right of D (C>D leaves C's left edge), and A is left of C (A>C enters C's left edge).
    expect(pathD('t_c', 't_d'), 'C>D starts at the left edge of C, at its new position').toMatch(/^M\s*600[ ,]+35\b/)
    expect(pathD('t_a', 't_c'), 'A>C ends at the left edge of C, at its new position').toMatch(/600[ ,]+35$/)
  })

  it('a pinned card keeps its pin when its state changes on reload', async () => {
    await h.renderPlugin()
    h.hover('t_c')
    nextFrame()
    h.pressKey('p')
    h.leave('t_c')
    nextFrame()
    expect(pinnedId(), 'C is pinned before the reload').toBe('t_c')

    h.setBoard(movedBoard())
    h.setRects({ ...RECTS, t_c: MOVED_C })
    await h.refresh()
    nextFrame()

    expect(pinnedId(), 'after C changes state on reload, the pin still sits on C').toBe('t_c')
    expect(h.pathPairs(), 'the pinned C keeps its three direct edges after the reload').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
  })

  // Index: not asserted here. The dashboard bundle is a plain IIFE that exports nothing, so a
  // The index builder is not exported by the bundle, so it cannot be spied on as the spec asks. The seam must be named first.
  it.todo('adjacency index is built once for ten hovers at constant edges, and rebuilt after a new edges array')
})

describe('kanban dashboard plugin: no computed style during a hover', () => {
  it('a hover and its frame call no getComputedStyle', async () => {
    await h.renderPlugin()
    const spy = vi.spyOn(globalThis, 'getComputedStyle')
    try {
      globalThis.getComputedStyle(document.documentElement)
      expect(spy, 'sanity: the spy observes a direct call, so the check below is meaningful').toHaveBeenCalledTimes(1)
      spy.mockClear()

      h.hover('t_c')
      nextFrame()
      expect(h.pathPairs(), 'sanity: the frame of the hover draws the three edges, so the layer really rendered').toHaveLength(3)
      h.leave('t_c')
      h.hover('t_a')
      nextFrame()

      expect(spy, 'a hover and its frame must not read the computed style: the tone is not recomputed per render').not.toHaveBeenCalled()
    } finally {
      spy.mockRestore()
    }
  })

  // Theme: not asserted here. The spec leaves the event or observer open, and does
  // not name it, so the test cannot simulate the theme change without inventing that event. Kept as a todo until the event is chosen.
  it.todo('theme: changing --background-base re-derives the edge tone through the agreed event or observer')
})

describe('harness self-check: the simulated frame', () => {
  it('runs the callbacks queued before it, once, and defers those queued during it', () => {
    const ran: string[] = []
    requestAnimationFrame(() => {
      ran.push('first')
      requestAnimationFrame(() => ran.push('deferred'))
    })
    expect(ran, 'nothing runs before the frame').toEqual([])

    nextFrame()
    expect(ran, 'the frame runs the callback queued before it, not the one queued during it').toEqual(['first'])

    nextFrame()
    expect(ran, 'the next frame runs the deferred callback').toEqual(['first', 'deferred'])
  })
})
