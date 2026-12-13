// @vitest-environment jsdom
/**
 * Non-regression: the navigation band of the dashboard opens on keyboard focus, as it does on hover.
 *
 * The dashboard already behaves this way (`onFocus` opens the hover, `onBlur` closes it unless the
 * focus enters the band, and the card is a focusable button). These cases are GREEN on purpose: they
 * freeze that behaviour so it cannot be lost. The same behaviour is written as red tests for the
 * desktop board, which has no focus entry yet (board-dependency-navigation-focus.test.tsx).
 *
 * Focus is produced by the DOM itself: `element.focus()` fires focusout on the previous element and
 * focusin on the new one, each carrying the other end as relatedTarget — what a Tab produces in a
 * browser. Leaving the board is a `blur()` of the focused element, which falls back on the body.
 */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { boardFixture, installKanbanHarness, RECTS } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

const DOWN = '\u2193'

// The lane band spans 0..2000 in content coordinates (see the harness), so these sit outside it.
const rect = (left: number, top: number): Rect => ({ left, top, right: left + 100, bottom: top + 50 })
const ABOVE = (left: number) => rect(left, -300)
const BELOW = (left: number) => rect(left, 2100)
const withRects = (over: Record<string, Rect>): Record<string, Rect> => ({ ...RECTS, ...over })

const task = (id: string, status: string) => ({
  id,
  title: id,
  status,
  assignee: null,
  tenant: null,
  priority: 0,
  created_at: 0
})

const boardOf = (columns: [string, string[]][], links: [string, string][]) => ({
  columns: columns.map(([name, ids]) => ({ name, tasks: ids.map(id => task(id, name)) })),
  assignees: [],
  tenants: [],
  latest_event_id: 0,
  now: 0,
  edges: links.map(([parent, child]) => ({ parent, child }))
})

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

// Lane window and reduced motion: the plugin reads `clientWidth`/`scrollLeft` of the lane only, and
// asks `matchMedia` when it scrolls. Same stubs as the other navigation test files, removed after each test.
const isLane = (el: Element) => el.classList.contains('hermes-kanban-columns')
let laneWidth = 2000
let laneScroll = 0

let scrolls: { el: Element; options: unknown }[] = []
const originalScrollIntoView = Element.prototype.scrollIntoView
const originalMatchMedia = window.matchMedia

beforeEach(() => {
  scrolls = []
  laneWidth = 2000
  laneScroll = 0
  Element.prototype.scrollIntoView = function (this: Element, options?: unknown) {
    scrolls.push({ el: this, options })
  }
  window.matchMedia = ((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    dispatchEvent: () => false
  })) as unknown as typeof window.matchMedia
  Object.defineProperty(HTMLElement.prototype, 'clientWidth', {
    configurable: true,
    get(this: HTMLElement) {
      return isLane(this) ? laneWidth : 0
    }
  })
  Object.defineProperty(HTMLElement.prototype, 'scrollLeft', {
    configurable: true,
    get(this: HTMLElement) {
      return isLane(this) ? laneScroll : 0
    },
    set(this: HTMLElement, value: number) {
      if (isLane(this)) laneScroll = value
    }
  })
})

afterEach(() => {
  Element.prototype.scrollIntoView = originalScrollIntoView
  window.matchMedia = originalMatchMedia
  Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth')
  Reflect.deleteProperty(HTMLElement.prototype, 'scrollLeft')
})

async function open(board: unknown = boardFixture(), rects: Record<string, Rect> = RECTS) {
  h.setBoard(board)
  h.setRects(rects)
  await h.renderPlugin()
}

const hoverAndDraw = (id: string) => {
  h.hover(id)
  h.nextFrame()
}

const cardOf = (id: string) => {
  const el = h.cardOf(id)

  expect(el, `the card ${id} must be rendered`).not.toBeNull()

  return el!
}

const bandRoot = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')

const navCard = () => bandRoot()?.getAttribute('data-nav-card') ?? null

const counter = () => (bandRoot()?.textContent ?? '').match(/\d+(?:\/\d+)?/g) ?? []

const bandButton = (arrow: string) =>
  [...(bandRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])].find(
    button => button.textContent?.trim() === arrow
  ) ?? null

const focusOn = (el: HTMLElement) =>
  act(() => {
    el.focus()
  })

const activeElement = () => document.activeElement

// Leaving the board: the focused element blurs and nothing takes the focus.
const blurAway = () =>
  act(() => {
    const active = activeElement()

    if (active instanceof HTMLElement) {
      active.blur()
    }
  })

// A real arrow key carries its physical name in `key` too; the plugin reads the arrows from it.
const ARROW_KEYS: Record<string, string> = { '\u2191': 'ArrowUp', '\u2193': 'ArrowDown' }

// An arrow key from the focused element, as the browser sends it.
const pressArrow = (arrow: string) => {
  const active = activeElement()
  const target = active instanceof HTMLElement ? active : document.body
  const key = ARROW_KEYS[arrow] ?? arrow
  const event = new KeyboardEvent('keydown', { key, code: key, bubbles: true, cancelable: true })

  act(() => {
    target.dispatchEvent(event)
  })

  return event
}

const lastScroll = () => scrolls[scrolls.length - 1]

describe('kanban dashboard plugin: the navigation band opens on focus (non-regression)', () => {
  it('opens the band of a card when the card takes the focus, with the same total as a hover', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))

    hoverAndDraw('t_c')
    expect(counter(), 'precondition: a hover of C counts its two off-screen linked cards').toEqual(['2'])
    h.leave('t_c')
    h.nextFrame()
    expect(bandRoot(), 'precondition: the pointer left C, so the band is gone').toBeNull()

    focusOn(cardOf('t_c'))
    h.nextFrame()

    expect(bandRoot(), 'the focus on C must open its band').not.toBeNull()
    expect(counter(), 'the band opened by focus counts the same off-screen cards as the band opened by hover').toEqual([
      '2'
    ])
  })

  it('steps from a band opened by focus to an off-screen linked card and consumes the arrow', async () => {
    await open(boardFixture(), withRects({ t_d: BELOW(400) }))
    focusOn(cardOf('t_c'))
    h.nextFrame()
    expect(bandRoot(), 'precondition: the focus on C opens its band').not.toBeNull()

    const event = pressArrow(DOWN)

    expect(event.defaultPrevented, 'the down arrow steps the band, so the page must not also scroll it').toBe(true)
    expect(lastScroll()?.el, 'the down step selects the off-screen linked card D').toBe(cardOf('t_d'))
  })

  it('keeps the focus on the card when the band opens', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))
    const card = cardOf('t_c')

    focusOn(card)
    h.nextFrame()

    expect(bandRoot(), 'precondition: the band opened at focus, or not taking the focus proves nothing').not.toBeNull()
    expect(activeElement(), 'the band must not take the focus from the card that opened it').toBe(card)
  })

  it('moves the band from one card to the next when the focus moves between the cards', async () => {
    await open(
      pairBoard(),
      withRects({ t_s: rect(10, 300), t_t: rect(10, 500), t_x: ABOVE(200), t_y: BELOW(200), t_u: BELOW(400) })
    )
    focusOn(cardOf('t_s'))
    h.nextFrame()
    expect(navCard(), 'precondition: the focus on S shows the band of S').toBe('t_s')
    expect(counter(), 'precondition: S has two off-screen linked cards').toEqual(['2'])

    focusOn(cardOf('t_t'))
    h.nextFrame()

    expect(navCard(), 'the band of S is gone: the band now belongs to T').toBe('t_t')
    expect(counter(), 'the band of T counts its own off-screen linked card').toEqual(['1'])
  })

  it('keeps the band and its list when the focus moves from the card into the band', async () => {
    await open(
      pairBoard(),
      withRects({ t_s: rect(10, 300), t_t: rect(10, 500), t_x: ABOVE(200), t_y: BELOW(200), t_u: BELOW(400) })
    )
    focusOn(cardOf('t_s'))
    h.nextFrame()
    const button = bandButton(DOWN)
    expect(button, 'precondition: the down step of the band of S is rendered').not.toBeNull()
    const before = counter()

    focusOn(button!)
    h.nextFrame()

    expect(bandRoot(), 'the band must stay open while the focus is inside it').not.toBeNull()
    expect(navCard(), 'the band must still be the one of S').toBe('t_s')
    expect(counter(), 'the list and the counter must not change when the focus enters the band').toEqual(before)
    expect(scrolls, 'taking the focus must not step: nothing is scrolled').toEqual([])
  })

  it('closes the band when the focus leaves both the card and its band', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))
    focusOn(cardOf('t_c'))
    h.nextFrame()
    expect(bandRoot(), 'precondition: the focus on C opens its band').not.toBeNull()

    blurAway()
    h.nextFrame()

    expect(bandRoot(), 'the focus left the card and its band: the band must go').toBeNull()
  })

  it('opens no band and consumes no arrow on a card whose links are all on screen', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))
    focusOn(cardOf('t_c'))
    h.nextFrame()
    expect(bandRoot(), 'precondition: the focus on a card with an off-screen link opens a band').not.toBeNull()

    focusOn(cardOf('t_e'))
    h.nextFrame()

    expect(bandRoot(), 'the focus on a card with no off-screen link must open no band').toBeNull()
    const event = pressArrow(DOWN)
    expect(event.defaultPrevented, 'with no band the down arrow is not consumed').toBe(false)
  })
})
