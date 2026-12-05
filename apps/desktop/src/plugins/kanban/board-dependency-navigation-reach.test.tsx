/**
 * Reach of the off-screen controls on the REAL desktop board: the pointer can cross from a card onto its
 * navigation zone without losing the controls, the zone flags when its card is hovered, and it goes away
 * when the pointer leaves for empty space.
 *
 * Port of web/src/plugins/kanban-dashboard-navigation-reach.test.tsx. The full height of the zone is not
 * measured here: jsdom has no layout engine, so that rule is checked in a browser, not in this file.
 * Only the kanban REST layer is mocked. The assertions read the DOM only.
 */
import { describe, expect, it, vi } from 'vitest'

import type * as KanbanApi from './api'
import { ABOVE, BELOW, boardOf, installNavHarness, scope } from './board-dependency-navigation-test-utils'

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

// A is hovered in column 0. Its two targets are C one column to the right, above the band, and D two
// columns to the right, below the band: both are off screen and listed on the right side of A.
const twoCardBoard = () =>
  boardOf(
    [
      ['ready', ['t_a']],
      ['running', ['t_c']],
      ['review', ['t_d']]
    ],
    [
      ['t_a', 't_c'],
      ['t_a', 't_d']
    ]
  )

const openTwo = () => h.open(twoCardBoard(), { t_a: 300, t_c: ABOVE, t_d: BELOW })

const zoneOf = (side: 'left' | 'right') => h.controlRoot(side)

// A pointer move from the card onto another element: the browser fires mouseout on the card.
const leaveCardTo = (id: string, to: Element | null) => {
  h.moveBetween(h.card(id), to)
}

describe('kanban desktop board: reach of the off-screen controls', () => {
  it('keeps the controls and the arrows when the pointer moves from the card onto the zone', async () => {
    await openTwo()
    h.hoverAndDraw('t_a')
    const zone = zoneOf('right')
    expect(zone, 'precondition: the right zone is shown for hovered A').not.toBeNull()

    leaveCardTo('t_a', zone)
    h.nextFrame()

    expect(zoneOf('right'), 'the right zone must still be rendered after the pointer moved onto it').not.toBeNull()
    expect(h.pathPairs(), 'the arrows from A must stay drawn after the pointer moved onto the zone').toEqual([
      't_a>t_c',
      't_a>t_d'
    ])
  })

  it('keeps the controls when the pointer moves from the card onto a part of the zone other than the controls', async () => {
    await openTwo()
    h.hoverAndDraw('t_a')
    const zone = zoneOf('right')
    const counterPart = zone?.querySelector<HTMLElement>('[data-nav-count]') ?? zone?.lastElementChild ?? null
    expect(counterPart, 'precondition: the counter is rendered inside the zone').not.toBeNull()

    leaveCardTo('t_a', counterPart)
    h.nextFrame()

    expect(zoneOf('right'), 'the right zone must still be rendered when the pointer is on its counter').not.toBeNull()
    expect(h.pathPairs(), 'the arrows from A must stay drawn when the pointer is on a part of the zone').toEqual([
      't_a>t_c',
      't_a>t_d'
    ])
  })

  it('removes the controls when the pointer leaves the zone for empty space and the card is not pinned', async () => {
    await openTwo()
    h.hoverAndDraw('t_a')
    const zone = zoneOf('right')
    expect(zone, 'precondition: the right zone is shown for hovered A').not.toBeNull()

    h.moveBetween(zone!, scope())
    h.nextFrame()

    expect(zoneOf('right'), 'the right zone must be removed once the pointer leaves for empty space').toBeNull()
    expect(h.pathPairs(), 'the arrows must be removed once the pointer leaves for empty space').toEqual([])
  })

  // The zone marks itself as reached only while its card is hovered.
  it('marks the zone as reached while its card is hovered', async () => {
    await openTwo()
    h.hoverAndDraw('t_a')

    expect(
      zoneOf('right')?.getAttribute('data-reach'),
      'the zone of a hovered card must carry data-reach="hover"'
    ).toBe('hover')
  })

  it('drops the reach marker when the card stays pinned but is no longer hovered', async () => {
    await openTwo()
    h.hoverAndDraw('t_a')
    h.pressKey('p')
    h.nextFrame()
    expect(h.pinnedIds(), 'precondition: P pins the hovered card A').toEqual(['t_a'])

    h.leave('t_a')
    h.nextFrame()

    expect(zoneOf('right'), 'the pinned card A must keep its right zone when no longer hovered').not.toBeNull()
    expect(
      zoneOf('right')?.hasAttribute('data-reach'),
      'the zone must not carry the reach marker once its card is no longer hovered'
    ).toBe(false)
  })
})
