/**
 * Navigation follows the target card, inside the one band of that card, with a way back to the source.
 * The band of the desktop board, checked on the REAL board.
 *
 * Only the kanban REST layer is mocked. The assertions read the DOM only. Real sizes, the real
 * vertical stack and the pointer behaviour of the band are checked on the app, not here: jsdom has
 * no layout engine and no stylesheet.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { resetBinding, setBinding } from '@/store/keybinds'

import type * as KanbanApi from './api'
import { ABOVE, boardOf, DOWN, installNavHarness, scope, UP } from './board-dependency-navigation-test-utils'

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

const RETURN_ACTION = 'kanban.returnToDependencySource'
const BAND_W = 28
const CARD_H = 50

// Layout (content coordinates): a card is 100 px wide, columns are 200 px apart, the first card starts at 10 px.
const cardLeft = (column: number) => 200 * column + 10
const cardRight = (column: number) => cardLeft(column) + 100

// The source A sits in column 0, with C above the band (one column right) and D below it (two columns right).
const twoRightBoard = () =>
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

// The pinned source t_s sits in column 0, with t_r above the band and two columns right.
const oneRightBoard = () =>
  boardOf(
    [
      ['ready', ['t_s']],
      ['running', ['t_x']],
      ['review', ['t_r']]
    ],
    [['t_s', 't_r']]
  )

// The pinned source t_s sits in column 1, with one card linked on its left (column 0, above the band).
const leftBoard = () =>
  boardOf(
    [
      ['ready', ['t_l']],
      ['running', ['t_s']]
    ],
    [['t_l', 't_s']]
  )

const bandsOnPage = () => scope().querySelectorAll('[data-kanban-edges-nav]')
const liveTexts = () =>
  [...scope().querySelectorAll<HTMLElement>('[aria-live="polite"]')].map(el => el.textContent?.trim() ?? '')
const backButton = () => h.bandRoot()?.querySelector<HTMLElement>('button[data-nav-count]') ?? null

const pinAndDraw = (id: string) => {
  h.hoverAndDraw(id)
  h.pressKey('p')
  h.nextFrame()
}

afterEach(() => {
  resetBinding(RETURN_ACTION)
})

describe('kanban desktop board: the navigation band sits inside its card', () => {
  it('the band sits inside the card, flush with its right edge, and is as wide as the band', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')

    const frame = h.bandRoot()?.parentElement
    expect(h.bandRoot(), 'the band must be rendered for the pinned card').not.toBeNull()
    expect(frame?.getAttribute('x'), 'the band must start at the card right edge minus 28 px').toBe(
      String(cardRight(0) - BAND_W)
    )
    expect(frame?.getAttribute('width'), 'the band must be 28 px wide').toBe(String(BAND_W))
  })

  it('the band never moves to the left edge of the card, even with a card linked on its left', async () => {
    await h.open(leftBoard(), { t_l: ABOVE, t_s: 300 })
    pinAndDraw('t_s')

    expect(bandsOnPage().length, 'exactly one band is shown for the pinned card').toBe(1)
    expect(h.bandRoot()?.parentElement?.getAttribute('x'), 'the band must sit on the right edge of the card').toBe(
      String(cardRight(1) - BAND_W)
    )
  })

  it('stays reachable when less than the band width of the card is visible', async () => {
    // The window is [100, 250] and the card [10, 110]: only 10 px of the card show, so the band stays in the window
    // at x=100 and overhangs the card by 18 px. That is the rule: reachable first, inside the card second.
    await h.open(oneRightBoard(), { t_r: ABOVE })
    h.setLaneWindow(150, 100)
    pinAndDraw('t_s')

    expect(
      h.bandRoot()?.parentElement?.getAttribute('x'),
      'the band must stay reachable in the window at x=100 when less than 28 px of its card is visible'
    ).toBe('100')
  })

  it('the band spans the full height of the card it sits in', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')

    expect(h.bandRoot()?.parentElement?.getAttribute('height'), 'the band height must equal the card height').toBe(
      String(CARD_H)
    )
  })
})

describe('kanban desktop board: the band holds the step controls, in a fixed DOM order', () => {
  it('the band lists previous, counter, next, in that DOM order', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')

    const parts = [...(h.bandRoot()?.querySelectorAll<HTMLElement>('button, [data-nav-count]') ?? [])].map(el =>
      el.tagName === 'BUTTON' ? el.textContent?.trim() : 'counter'
    )
    expect(parts, 'the band must hold the previous button, then the counter, then the next button').toEqual([
      UP,
      'counter',
      DOWN
    ])
  })
})

describe('kanban desktop board: after a step the band moves to the target card', () => {
  it('after a down step, a single band sits on the target and none on the source', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')
    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'before any step the band belongs to the source').toBe('t_s')

    h.bandStep(DOWN)
    h.nextFrame()

    expect(bandsOnPage().length, 'after one step there is one band, on the target').toBe(1)
    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'the band must be carried by the target card').toBe('t_r')
    expect(h.bandRoot()?.textContent, 'the counter gives the position of the target').toContain('1/1')
  })

  it('after a step the single live region announces the position and the target title', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')

    h.bandStep(DOWN)
    h.nextFrame()

    expect(liveTexts(), 'the live region must announce "{pos} of {total}: {title}" of the target').toContain('1 of 1: t_r')
  })
})

describe('kanban desktop board: the counter on a target is a way back to the source', () => {
  it('on a target the counter is a button named after the source, with its shortcut', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')
    expect(backButton(), 'on the source the counter is not a button').toBeNull()

    h.bandStep(DOWN)
    h.nextFrame()

    const back = backButton()
    expect(back, 'on the target the counter is a button with aria-keyshortcuts').not.toBeNull()
    expect(back?.tagName, 'the back control must be a button element').toBe('BUTTON')
    expect(back?.getAttribute('aria-label'), 'the back button must name the source with its position').toBe(
      'Back to the source card: t_s (1 of 1)'
    )
    expect(back?.getAttribute('aria-keyshortcuts'), 'the back button must advertise the O shortcut').toBe('O')
  })

  it('a click on the back button scrolls to the source and puts the band back on it', async () => {
    const scrollSpy = vi.spyOn(Element.prototype, 'scrollIntoView')
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')
    h.bandStep(DOWN)
    h.nextFrame()

    expect(backButton(), 'precondition: the back button is rendered on the target').not.toBeNull()
    backButton()!.click()
    h.nextFrame()

    const sourceCall = scrollSpy.mock.contexts.findIndex(el => (el as HTMLElement).dataset?.taskId === 't_s')
    expect(sourceCall, 'the source card must be scrolled into view').toBeGreaterThanOrEqual(0)
    expect(scrollSpy.mock.calls[sourceCall]?.[0], 'the source must be centred vertically, nearest horizontally').toEqual({
      behavior: 'smooth',
      block: 'center',
      inline: 'nearest'
    })
    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'the band must go back to the source').toBe('t_s')
    expect(backButton(), 'on the source the counter is no longer a button').toBeNull()
  })

  it('after a return, the next down press goes back to the first card after the source', async () => {
    await h.open(twoRightBoard(), { t_c: ABOVE, t_d: 2100 })
    pinAndDraw('t_a')
    h.bandStep(DOWN)
    h.nextFrame()
    expect(h.bandRoot()?.textContent, 'precondition: the first step reads 1/2').toContain('1/2')

    backButton()!.click()
    h.nextFrame()
    h.bandStep(DOWN)
    h.nextFrame()

    expect(
      h.bandRoot()?.textContent,
      'a return resets the position: the next down press goes to the first card after the source, 1/2'
    ).toContain('1/2')
  })
})

describe('kanban desktop board: the return shortcut', () => {
  it('the O key returns to the source after a step', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')
    h.bandStep(DOWN)
    h.nextFrame()
    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'precondition: after the step the band is on the target').toBe(
      't_r'
    )

    h.pressKey('o')
    h.nextFrame()

    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'the O key must bring the band back to the source').toBe('t_s')
  })

  it('the O key does nothing when no step is in progress', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')
    const before = h.bandRoot()?.textContent

    h.pressKey('o')
    h.nextFrame()

    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'without a step the band stays on the source').toBe('t_s')
    expect(h.bandRoot()?.textContent, 'without a step the counter is unchanged').toBe(before)
  })

  it('the return key is the registered action, and a rebinding replaces O', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')
    h.bandStep(DOWN)
    h.nextFrame()

    setBinding(RETURN_ACTION, ['k'])
    h.pressKey('o')
    h.nextFrame()
    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'once rebound, O must no longer return').toBe('t_r')

    h.pressKey('k')
    h.nextFrame()
    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'the new key must return to the source').toBe('t_s')
  })
})

describe('kanban desktop board: the band stays a control, not a card detail', () => {
  it('a click on a band button opens no dialog, and the step still runs', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE })
    pinAndDraw('t_s')
    h.leave('t_s')
    h.nextFrame()

    h.bandStep(DOWN)
    h.nextFrame()

    expect(scope().querySelector('[role="dialog"]'), 'a click on the band must not open a card dialog').toBeNull()
    expect(h.bandRoot()?.getAttribute('data-nav-card'), 'the step from an unhovered pinned card still runs').toBe('t_r')
  })
})

describe('kanban desktop board: the legend names the return key', () => {
  it('the legend gives the current return key with its meaning', async () => {
    await h.open(oneRightBoard(), { t_r: ABOVE }, 'always')

    expect(scope().textContent, 'the legend must give "O: back to the source card"').toContain(
      'O: back to the source card'
    )
  })
})
