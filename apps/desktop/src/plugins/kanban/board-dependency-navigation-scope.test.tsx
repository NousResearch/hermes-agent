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

// s feeds a, a feeds b, p feeds s: one indirect member only, so b can lie on screen alone.
const chainBoard = () =>
  boardOf(
    [
      ['ready', ['t_p']],
      ['running', ['t_s', 't_b']],
      ['review', ['t_a']]
    ],
    [
      ['t_s', 't_a'],
      ['t_a', 't_b'],
      ['t_p', 't_s']
    ]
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

  it('a group member on screen stays out of the band', async () => {
    await h.open(chainBoard(), { ...TOPS, t_b: 10 })
    h.hoverAndDraw('t_s')
    toggleScope()

    expect(
      scope().querySelector('path[data-parent="t_a"][data-child="t_b"]'),
      'precondition: the link to the on-screen member is drawn as an edge of the group'
    ).not.toBeNull()
    expect(h.bandCounter(), 'the on-screen member adds nothing: the two off-screen members only').toEqual(['2'])

    h.bandStep(DOWN)
    expect(carrier(), 'the down step goes to the direct child, not to the on-screen member').toBe('t_a')

    h.bandStep(UP)
    expect(carrier(), 'the up step goes to the direct parent').toBe('t_p')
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
