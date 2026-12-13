/**
 * The navigation band opens on focus, as it does on hover, on the REAL desktop kanban board.
 *
 * Focus is produced by the DOM itself: `element.focus()` moves the focus and fires focusout on the
 * previous element and focusin on the new one, each carrying the other end as relatedTarget — what
 * Tab produces in a browser. Leaving the board is a `blur()` of the focused element: the focus falls
 * back on the page body, as at the end of the tab order.
 *
 * A real keydown targets the focused element, so the arrows are dispatched there.
 * Only the kanban REST layer is mocked. The assertions read the DOM only.
 */
import { act } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type * as KanbanApi from './api'
import { ABOVE, BELOW, boardOf, DOWN, installNavHarness, scope } from './board-dependency-navigation-test-utils'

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

// The one focusable stop of a card: its pin button.
const pinOf = (id: string) => {
  const pin = h.card(id).querySelector<HTMLButtonElement>('[data-kanban-edges-pin]')

  expect(pin, `the card ${id} must render its pin button`).not.toBeNull()

  return pin!
}

const focusOn = (el: HTMLElement) => act(() => el.focus())

const activeElement = () => scope().ownerDocument.activeElement

// Leaving the board: the focused element blurs and nothing takes the focus.
const blurAway = () =>
  act(() => {
    const active = activeElement()

    if (active instanceof HTMLElement) {
      active.blur()
    }
  })

// A real arrow key carries its physical name in `key` too; the products read the arrows from it.
const ARROW_KEYS: Record<string, string> = { '\u2191': 'ArrowUp', '\u2193': 'ArrowDown' }

// An arrow key from the focused element, as the browser sends it.
const pressArrow = (arrow: string) => {
  const active = activeElement()
  const target = active instanceof HTMLElement ? active : scope()
  const key = ARROW_KEYS[arrow] ?? arrow
  const event = new KeyboardEvent('keydown', { key, code: key, bubbles: true, cancelable: true })

  act(() => {
    target.dispatchEvent(event)
  })

  return event
}

const navCard = () => h.bandRoot()?.dataset.navCard ?? null

// C (running) feeds D (review) and is fed by A and B (ready); E is linked to nothing.
const baseBoard = () =>
  boardOf(
    [
      ['ready', ['t_a', 't_b', 't_e']],
      ['running', ['t_c']],
      ['review', ['t_d']]
    ],
    [
      ['t_a', 't_c'],
      ['t_b', 't_c'],
      ['t_c', 't_d']
    ]
  )

// S has two off-screen children in its own link set; T has one: each card brings its own band.
const pairBoard = () =>
  boardOf(
    [
      ['ready', ['t_s', 't_t']],
      ['running', ['t_x', 't_y']],
      ['review', ['t_u']]
    ],
    [
      ['t_s', 't_x'],
      ['t_s', 't_y'],
      ['t_t', 't_u']
    ]
  )

describe('kanban desktop board: the navigation band opens on focus', () => {
  it('opens the band of a card when its pin button takes the focus, with the same total as a hover', async () => {
    await h.open(baseBoard(), { t_a: ABOVE, t_b: BELOW })

    h.hoverAndDraw('t_c')
    expect(h.bandCounter(), 'precondition: a hover of C counts its two off-screen linked cards').toEqual(['2'])
    h.leave('t_c')
    h.nextFrame()
    expect(h.bandRoot(), 'precondition: the pointer left C, so the band is gone').toBeNull()

    focusOn(pinOf('t_c'))
    h.nextFrame()

    expect(h.bandRoot(), 'the focus on the pin button of C must open its band').not.toBeNull()
    expect(
      h.bandCounter(),
      'the band opened by focus counts the same off-screen cards as the band opened by hover'
    ).toEqual(['2'])
  })

  it('steps from a band opened by focus to an off-screen linked card and consumes the arrow', async () => {
    await h.open(baseBoard(), { t_d: BELOW })
    focusOn(pinOf('t_c'))
    h.nextFrame()
    expect(h.bandRoot(), 'precondition: the focus on the pin button of C opens its band').not.toBeNull()

    const event = pressArrow(DOWN)

    expect(event.defaultPrevented, 'the down arrow steps the band, so the page must not also scroll it').toBe(true)
    expect(h.lastScroll()?.el, 'the down step selects the off-screen linked card D').toBe(h.card('t_d'))
  })

  it('keeps the focus on the pin button when the band opens', async () => {
    await h.open(baseBoard(), { t_a: ABOVE })
    const pin = pinOf('t_c')

    focusOn(pin)
    h.nextFrame()

    expect(h.bandRoot(), 'precondition: the band opened at focus, or not taking the focus proves nothing').not.toBeNull()
    expect(activeElement(), 'the band must not take the focus from the pin button that opened it').toBe(pin)
  })

  it('moves the band from one card to the next when the focus moves between their pin buttons', async () => {
    await h.open(pairBoard(), { t_x: ABOVE, t_y: BELOW, t_u: BELOW })
    focusOn(pinOf('t_s'))
    h.nextFrame()
    expect(navCard(), 'precondition: the focus on S shows the band of S').toBe('t_s')
    expect(h.bandCounter(), 'precondition: S has two off-screen linked cards').toEqual(['2'])

    focusOn(pinOf('t_t'))
    h.nextFrame()

    expect(navCard(), 'the band of S is gone: the band now belongs to T').toBe('t_t')
    expect(h.bandCounter(), 'the band of T counts its own off-screen linked card').toEqual(['1'])
  })

  it('keeps the band and its list when the focus moves from the pin button into the band', async () => {
    await h.open(pairBoard(), { t_x: ABOVE, t_y: BELOW })
    focusOn(pinOf('t_s'))
    h.nextFrame()
    const button = h.bandButton(DOWN)
    expect(button, 'precondition: the down step of the band of S is rendered').not.toBeNull()
    const before = h.bandCounter()

    focusOn(button!)
    h.nextFrame()

    expect(h.bandRoot(), 'the band must stay open while the focus is inside it').not.toBeNull()
    expect(navCard(), 'the band must still be the one of S').toBe('t_s')
    expect(h.bandCounter(), 'the list and the counter must not change when the focus enters the band').toEqual(before)
    expect(h.scrolls(), 'taking the focus must not step: nothing is scrolled').toEqual([])
  })

  it('closes the band when the focus leaves both the card and its band', async () => {
    await h.open(baseBoard(), { t_a: ABOVE })
    focusOn(pinOf('t_c'))
    h.nextFrame()
    expect(h.bandRoot(), 'precondition: the focus on the pin button of C opens its band').not.toBeNull()

    blurAway()
    h.nextFrame()

    expect(h.bandRoot(), 'the focus left the card and its band: the band must go').toBeNull()
  })

  it('opens no band and consumes no arrow on a card whose links are all on screen', async () => {
    await h.open(baseBoard(), { t_a: ABOVE })
    focusOn(pinOf('t_c'))
    h.nextFrame()
    expect(h.bandRoot(), 'precondition: the focus on a card with an off-screen link opens a band').not.toBeNull()

    focusOn(pinOf('t_e'))
    h.nextFrame()

    expect(h.bandRoot(), 'the focus on a card with no off-screen link must open no band').toBeNull()
    const event = pressArrow(DOWN)
    expect(event.defaultPrevented, 'with no band the down arrow is not consumed').toBe(false)
  })
})
