/**
 * The navigation band follows the drawn scope, on the REAL desktop kanban board.
 *
 * The band lists the cards the drawn edges reach: the direct parents and children in the `direct`
 * scope, every member joined by an edge of the group in the `cluster` scope. A scope switch reuses
 * the measure of the hover and leaves a frozen list alone. Only the kanban REST layer is mocked;
 * layout is simulated by ./board-dependency-navigation-test-utils.
 */
import { fireEvent } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type * as KanbanApi from './api'
import { ABOVE, BELOW, boardOf, DOWN, installNavHarness, scope, UP } from './board-dependency-navigation-test-utils'

const fixture = vi.hoisted(() => ({ board: null as unknown }))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 20 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => fixture.board),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  fetchTask: vi.fn(async () => null)
}))

const h = installNavHarness(board => {
  fixture.board = board
})

const COLUMNS: [string, string[]][] = [
  ['ready', ['t_q', 't_p']],
  ['running', ['t_s', 't_b']],
  ['review', ['t_a']],
  ['done', ['t_y', 't_x']]
]

// The group of s: p feeds s, s feeds a, a feeds b, and q feeds p. p and a are direct relatives of
// s; q (grand-parent) and b (grandchild) are indirect. x and y are linked to each other, outside it.
const LINKS: [string, string][] = [
  ['t_s', 't_a'],
  ['t_a', 't_b'],
  ['t_p', 't_s'],
  ['t_q', 't_p'],
  ['t_y', 't_x']
]

const groupBoard = () => boardOf(COLUMNS, LINKS)

// A cycle back to the source: a feeds s.
const cycleBoard = () => boardOf(COLUMNS, [...LINKS, ['t_a', 't_s']])

// s feeds three children, and c1 feeds g: two children lie on screen with their source, two members
// of the group off screen.
const wideGroupBoard = () =>
  boardOf(
    [
      ['ready', ['t_s', 't_c1']],
      ['running', ['t_c2', 't_g']],
      ['review', ['t_c3']]
    ],
    [
      ['t_s', 't_c1'],
      ['t_s', 't_c2'],
      ['t_s', 't_c3'],
      ['t_c1', 't_g']
    ]
  )

// Reading order of the group of s: c1 (col 0), c2 (col 1), g (col 1, below), c3 (col 2). The source s
// heads it. c1 and c2 lie on screen; g and c3 outside it.
const wideTops = { t_s: 10, t_c1: 90, t_c2: 10, t_g: BELOW, t_c3: BELOW }

// p feeds s, s feeds a and b. On a narrow window b lies outside it; the reading order is p, a, b and
// the source s sits between p and a.
const placeBoard = () =>
  boardOf(
    [
      ['ready', ['t_p', 't_s']],
      ['running', ['t_a']],
      ['review', ['t_b']]
    ],
    [
      ['t_p', 't_s'],
      ['t_s', 't_a'],
      ['t_s', 't_b']
    ]
  )

// Three parents of s: p1 and p2 lie on screen, p3 outside it. The reading order is p1, p2, p3 and the
// source s sits between p2 and p3.
const parentsBoard = () =>
  boardOf(
    [
      ['ready', ['t_p1']],
      ['running', ['t_p2', 't_s']],
      ['review', ['t_p3']]
    ],
    [
      ['t_p1', 't_s'],
      ['t_p2', 't_s'],
      ['t_p3', 't_s']
    ]
  )

// A card with no link at all: its scope holds itself alone.
const loneBoard = () =>
  boardOf(
    [
      ['ready', ['t_s']],
      ['running', ['t_x']]
    ],
    []
  )

// Reading order of the group off screen: p (col 0, above), q (col 0, below), b (col 1, below),
// a (col 2, above). The source s sits in column 1, on screen.
const TOPS = { t_s: 300, t_p: ABOVE, t_q: BELOW, t_b: BELOW, t_a: ABOVE, t_x: ABOVE, t_y: BELOW }

const band = (): HTMLElement => {
  const el = h.bandRoot()

  expect(el, 'a navigation band must be shown').not.toBeNull()

  return el!
}

const carrier = () => band().getAttribute('data-nav-card')

/** Presses the band's `arrow` step until it has no card left in that direction; returns the cards it selected. */
const walk = (arrow: string) => {
  const seen: string[] = []

  for (let i = 0; i < 8; i++) {
    const button = h.bandButton(arrow)

    expect(button, `the ${arrow} step button must be rendered`).not.toBeNull()

    if (button!.disabled) {
      break
    }

    fireEvent.click(button!)
    seen.push(carrier() ?? '')
  }

  return seen
}

/** Escape drops the pin and the held list, so the band sits on the source again. */
const backToSource = () => {
  h.pressKey('Escape')

  expect(carrier(), 'precondition: Escape puts the band back on the source').toBe('t_s')
}

const toggleScope = () => {
  const button = scope().querySelector<HTMLButtonElement>('[data-kanban-edges-scope]')

  expect(button, 'the legend must expose the scope switch').not.toBeNull()
  fireEvent.click(button!)
  expect(button!.getAttribute('aria-pressed'), 'precondition: the scope switch moved to the group').toBe('true')
}

describe('kanban desktop board: the navigation band follows the drawn scope', () => {
  it('the direct scope lists the parents and children of the shown card only', async () => {
    await h.open(groupBoard(), TOPS)
    h.hoverAndDraw('t_s')

    expect(h.bandCounter(), 'direct scope: the two direct relatives off screen').toEqual(['2'])

    h.bandStep(DOWN)
    expect(carrier(), 'the down step from the source goes to the direct child').toBe('t_a')
    expect(h.bandCounter(), 'the counter names the position of the direct child').toEqual(['2/2'])

    h.bandStep(UP)
    expect(carrier(), 'the up step from the child goes back to the direct parent').toBe('t_p')
    expect(h.bandCounter(), 'the counter names the position of the direct parent').toEqual(['1/2'])
  })

  it('the cluster scope lists every group member off screen, indirect ones included', async () => {
    await h.open(groupBoard(), TOPS)
    h.hoverAndDraw('t_s')
    toggleScope()

    expect(h.bandCounter(), 'cluster scope: the four group members off screen').toEqual(['4'])

    h.bandStep(DOWN)
    expect(carrier(), 'the first card after the source is its indirect grandchild').toBe('t_b')
    expect(h.bandCounter(), 'the band names the position of the grandchild').toEqual(['3/4'])

    h.bandStep(DOWN)
    expect(carrier(), 'the next card after the grandchild is the direct child').toBe('t_a')
    expect(h.bandCounter(), 'the band names the position of the direct child').toEqual(['4/4'])
  })

  it('the arrow keys step from the source to the group first and last card, and are consumed', async () => {
    await h.open(groupBoard(), TOPS)
    h.hoverAndDraw('t_s')
    toggleScope()

    expect(h.pressKey('ArrowDown'), 'the down step must consume the arrow key').toBe(false)
    expect(carrier(), 'the down arrow reaches the first card after the source, an indirect one').toBe('t_b')

    backToSource()

    expect(h.pressKey('ArrowUp'), 'the up step must consume the arrow key').toBe(false)
    expect(carrier(), 'the up arrow reaches the last card before the source, an indirect one').toBe('t_q')
  })

  it('a card outside the group stays out of the band, even when its link is drawn dimmed', async () => {
    await h.open(groupBoard(), TOPS, 'always')
    h.hoverAndDraw('t_s')
    toggleScope()

    expect(
      scope().querySelector('path[data-parent="t_y"][data-child="t_x"][data-dimmed="true"]'),
      'precondition: the link outside the group is drawn dimmed'
    ).not.toBeNull()

    const down = walk(DOWN)

    backToSource()

    const up = walk(UP)
    const listed = [...down, ...up]

    expect(listed.length, 'precondition: the band walks the cards of the group').toBeGreaterThan(0)
    expect(listed, `a card outside the group must never be listed, walked: ${listed.join(', ')}`).not.toContain('t_x')
    expect(listed, `a card outside the group must never be listed, walked: ${listed.join(', ')}`).not.toContain('t_y')
  })

  it('the source never appears in its own list, even when the group comes back to it', async () => {
    await h.open(cycleBoard(), TOPS)
    h.hoverAndDraw('t_s')
    toggleScope()

    expect(h.bandCounter(), 'the cycle adds no member: the four other members are off screen').toEqual(['4'])

    const down = walk(DOWN)

    backToSource()

    const up = walk(UP)
    const listed = [...down, ...up]

    expect(listed, `the source must never be listed, walked: ${listed.join(', ')}`).not.toContain('t_s')
  })

  it('lists every member of the group, the on-screen cards included, in reading order', async () => {
    await h.open(wideGroupBoard(), wideTops)
    h.hoverAndDraw('t_s')
    toggleScope()

    expect(h.bandCounter(), 'the group holds four members besides the source, on screen or not').toEqual(['4'])
    expect(walk(DOWN), 'the down steps read the whole group, from the first child to the last one').toEqual([
      't_c1',
      't_c2',
      't_g',
      't_c3'
    ])
  })

  it('a group entirely on screen shows no band and leaves the arrow keys to the page', async () => {
    await h.open(wideGroupBoard(), { ...wideTops, t_g: 10, t_c3: 10 })
    h.hoverAndDraw('t_s')
    toggleScope()

    expect(h.bandRoot(), 'no member of the group is off screen: no band').toBeNull()
    expect(h.pressKey('ArrowDown'), 'without a band the down arrow is not consumed').toBe(true)
  })

  it('the total counts every member of the group, whether the window shows it or not', async () => {
    await h.open(placeBoard(), {})
    h.setLaneWindow(300, 0)
    h.hoverAndDraw('t_s')
    toggleScope()

    expect(h.bandCounter(), 'the total counts the three members of the group, the on-screen ones too').toEqual(['3'])

    h.setLaneWindow(300, 400)
    h.scrollLane()
    h.nextFrame()

    expect(h.bandCounter(), 'a scroll changes neither the total nor the place of the source').toEqual(['3'])
    expect(h.pressKey('ArrowUp'), 'the up step from the source must be consumed').toBe(false)
    expect(carrier(), 'the source still sits after the same member, now off screen').toBe('t_p')
    expect(h.bandCounter(), 'the source keeps its place, and the total stays whole').toEqual(['1/3'])
  })

  it('a step lands on a card already on screen, without measuring the cards again', async () => {
    await h.open(wideGroupBoard(), wideTops)
    h.hoverAndDraw('t_s')
    toggleScope()
    h.resetRectReads()

    expect(h.pressKey('ArrowDown'), 'the down step must consume the arrow key').toBe(false)
    expect(carrier(), 'the down step lands on the first child of the group, already on screen').toBe('t_c1')
    expect(h.bandCounter(), 'the counter names the position of the on-screen child').toEqual(['1/4'])
    expect(h.rectReads(), 'a step reads no card rectangle').toHaveLength(0)
  })

  it('the direct scope lists the parents on screen with the off-screen one', async () => {
    await h.open(parentsBoard(), { t_p3: BELOW })
    h.hoverAndDraw('t_s')

    expect(h.bandCounter(), 'the direct scope holds the three parents, the on-screen ones included').toEqual(['3'])

    const down = walk(DOWN)

    backToSource()

    const up = walk(UP)

    expect(down, 'the down steps read the parent after the source').toEqual(['t_p3'])
    expect(up, 'the up steps read the two parents on screen, nearest first').toEqual(['t_p2', 't_p1'])
  })

  it('a card alone in its scope gets no band and keeps the arrow keys', async () => {
    await h.open(loneBoard(), {})
    h.hoverAndDraw('t_s')

    expect(h.bandRoot(), 'a card with no linked card gets no band').toBeNull()
    expect(h.pressKey('ArrowDown'), 'without a band the down arrow is left to the page').toBe(true)
  })

  it('a list frozen by a press keeps its cards and its total across a scroll', async () => {
    await h.open(groupBoard(), TOPS)
    h.hoverAndDraw('t_s')
    toggleScope()
    h.bandStep(DOWN)

    expect(carrier(), 'precondition: the first step selects the first card after the source').toBe('t_b')
    expect(h.bandCounter(), 'precondition: the frozen list holds the whole group').toEqual(['3/4'])

    h.setLaneWindow(400, 300)
    h.scrollLane()
    h.nextFrame()

    expect(carrier(), 'a frozen list keeps its selected card across a scroll').toBe('t_b')
    expect(h.bandCounter(), 'a frozen list keeps its total across a scroll').toEqual(['3/4'])
  })

  it('a scope switch updates the band without measuring the cards again', async () => {
    await h.open(groupBoard(), TOPS)
    h.hoverAndDraw('t_s')

    expect(h.bandCounter(), 'precondition: the direct scope lists the two direct relatives').toEqual(['2'])

    h.resetRectReads()
    toggleScope()

    expect(h.bandCounter(), 'the cluster scope lists the four group members off screen at once').toEqual(['4'])
    expect(h.rectReads(), 'a scope switch must reuse the measure of the hover').toHaveLength(0)
  })

  it('a frozen list keeps its cards and its position when the scope changes', async () => {
    await h.open(groupBoard(), TOPS)
    h.hoverAndDraw('t_s')
    h.bandStep(DOWN)

    expect(carrier(), 'precondition: the first step selects the direct child').toBe('t_a')
    expect(h.bandCounter(), 'precondition: the frozen list holds the two direct relatives').toEqual(['2/2'])

    h.resetRectReads()
    toggleScope()

    expect(carrier(), 'a frozen list keeps its selected card').toBe('t_a')
    expect(h.bandCounter(), 'a frozen list keeps its total').toEqual(['2/2'])
    expect(h.rectReads(), 'a scope switch must not measure the cards again').toHaveLength(0)
  })
})
