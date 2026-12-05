/**
 * The navigation band of the off-screen linked cards stays inside the visible part of the lane, on the
 * REAL desktop board. The band (28 px) sits inside its card, flush with the card's right edge; when the
 * card is partly outside the visible lane it is pulled back to the visible edge of the lane. The left
 * edge wins when the window is narrower than the band.
 *
 * Only the kanban REST layer is mocked. The assertions read the DOM only: the `x` of the frame that
 * holds the band, the counter and the step buttons.
 */
import { describe, expect, it, vi } from 'vitest'

import type * as KanbanApi from './api'
import { ABOVE, boardOf, DOWN, installNavHarness, UP } from './board-dependency-navigation-test-utils'

const fixture = vi.hoisted(() => ({ board: null as unknown }))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 3 }],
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

// Layout of the harness, in content coordinates: a card is 100 px wide, the columns are 200 px apart,
// the first card starts at 10 px. The band is 28 px wide.
const BAND_W = 28
const cardLeft = (column: number) => 200 * column + 10
const cardRight = (column: number) => cardLeft(column) + 100

// Board where the pinned card sits in the first column, with a card linked on its right two columns away.
const rightBoard = () =>
  boardOf(
    [
      ['ready', ['t_s']],
      ['running', ['t_x']],
      ['review', ['t_r']]
    ],
    [['t_s', 't_r']]
  )

// Board where the pinned card sits in the second column, with two cards linked on its left, in the first one.
const leftBoard = () =>
  boardOf(
    [
      ['ready', ['t_a', 't_b']],
      ['running', ['t_s']]
    ],
    [
      ['t_a', 't_s'],
      ['t_b', 't_s']
    ]
  )

const bandX = (): string | null | undefined => h.bandRoot()?.parentElement?.getAttribute('x')

// The band's frame is the parent of the band's root element; its `x` is the position under test.
const expectBandX = (expected: number, why: string) => {
  expect(h.bandRoot(), `${why}: the band must be rendered`).not.toBeNull()
  expect(bandX(), `${why}: the band must sit at x=${expected}`).toBe(String(expected))
}

// Pins the hovered card: the band then stays on that card whatever the pointer does.
const hoverAndPin = (id: string) => {
  h.hoverAndDraw(id)
  h.pressKey('p')
  h.nextFrame()
}

describe('kanban desktop board: navigation band stays inside the visible lane', () => {
  it('pulls the band back inside the visible right edge when the card sits past it', async () => {
    await h.open(rightBoard(), { t_r: 300 })
    h.setLaneWindow(100, 0)

    hoverAndPin('t_s')

    // Natural spot is the card's right edge minus the band (82). 82 + 28 > 0 + 100, so the band sits at 100 - 28.
    expectBandX(100 - BAND_W, 'the card right edge is past the visible right edge')
  })

  it('keeps the band against the card when there is room for it', async () => {
    await h.open(rightBoard(), { t_r: ABOVE })

    hoverAndPin('t_s')

    expectBandX(cardRight(0) - BAND_W, 'the band sits inside the card, flush with its right edge')
  })

  it('follows a horizontal scroll of the lane: the band moves to the new visible edge', async () => {
    await h.open(rightBoard(), { t_r: ABOVE })
    h.setLaneWindow(100, 100)

    hoverAndPin('t_s')

    expectBandX(100, 'before the scroll the band is pulled to the visible left edge at 100')

    h.setLaneWindow(100, 0)
    h.scrollLane()
    h.nextFrame()

    expectBandX(100 - BAND_W, 'after the scroll the card right edge is past the visible right edge')
  })

  it('keeps the band at the visible left edge when the window is narrower than the band', async () => {
    await h.open(rightBoard(), { t_r: ABOVE })
    h.setLaneWindow(20, 200)

    hoverAndPin('t_s')

    expectBandX(200, 'the window is narrower than the band: the band stays at the visible left edge')
  })

  it('steps up through the linked cards from the band, the lower card of the column first', async () => {
    await h.open(leftBoard(), {})
    h.setLaneWindow(350, 240)

    h.hoverAndDraw('t_s')
    expect(h.bandCounter(), 'both linked cards are off screen on the left: the counter reads the total').toEqual(['2'])
    expect(h.bandButton(DOWN)?.disabled, 'no card is read after the source: the down step is disabled').toBe(true)

    h.bandStep(UP)

    expect(h.bandCounter(), 'the up step from the band must select the lower card: 2/2').toEqual(['2/2'])
  })
})
