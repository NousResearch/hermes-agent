// @vitest-environment jsdom
/**
 * The navigation band of an off-screen linked card stays inside the visible part of the lane, on the
 * REAL dashboard kanban plugin (`plugins/kanban/dashboard/dist/index.js`, evaluated as-is in jsdom).
 *
 * There is one band, on the right edge of the pinned card. The band (28 px) sits inside its card, flush with
 * the card right edge; when the card is partly outside the visible lane it is pulled back to the visible edge
 * of the lane. The left edge wins when the window is narrower than the band.
 *
 * The shared harness simulates the layout: each card's rectangle is given in content coordinates here
 * and converted to the viewport by the lane scroll. The lane window (`clientWidth`, `scrollLeft`) is set
 * per test. The assertions read the DOM only: the `x` of the frame that holds the band, the counter and
 * the step buttons.
 */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { installKanbanHarness } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

const UP = '\u2191'

// Layout in content coordinates: a card is 100 px wide, the columns are 200 px apart, the first card
// starts at 10 px. The band is 28 px wide.
const BAND_W = 28
const at = (column: number, top = 10): Rect => {
  const left = 200 * column + 10

  return { left, top, right: left + 100, bottom: top + 50 }
}
const ABOVE = (column: number): Rect => at(column, -300)
const cardRight = (column: number) => at(column).right

// Lane window: the plugin reads `clientWidth` and `scrollLeft` of the lane only, so the getters below answer
// for it and return 0 for every other element. They are removed after each test.
const isLane = (el: Element) => el.classList.contains('hermes-kanban-columns')
let laneWidth = 2000
let laneScroll = 0
let contentRects: Record<string, Rect> = {}

// The harness reads the rectangles in viewport coordinates: a card moves left by the lane scroll.
const placeCards = () => {
  const viewport: Record<string, Rect> = {}

  for (const [id, r] of Object.entries(contentRects)) {
    viewport[id] = { left: r.left - laneScroll, top: r.top, right: r.right - laneScroll, bottom: r.bottom }
  }
  h.setRects(viewport)
}

const setLaneWindow = (width: number, scrollLeft = 0) => {
  laneWidth = width
  laneScroll = scrollLeft
  placeCards()
}

const originalScrollIntoView = Element.prototype.scrollIntoView
const originalMatchMedia = window.matchMedia

beforeEach(() => {
  laneWidth = 2000
  laneScroll = 0
  contentRects = {}
  Element.prototype.scrollIntoView = function () {
    return undefined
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

async function open(board: unknown, rects: Record<string, Rect>, width = 2000, scrollLeft = 0) {
  contentRects = rects
  laneWidth = width
  laneScroll = scrollLeft
  h.setConfig({ render_markdown: true })
  h.setBoard(board)
  placeCards()
  await h.renderPlugin()
}

const bandRoot = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')

// The band's frame is the parent of the band's root element; its `x` is the position under test.
const bandX = (): string | null | undefined => bandRoot()?.parentElement?.getAttribute('x')

const expectBandX = (expected: number, why: string) => {
  expect(bandRoot(), `${why}: the band must be rendered`).not.toBeNull()
  expect(bandX(), `${why}: the band must sit at x=${expected}`).toBe(String(expected))
}

const stepButton = (arrow: string) =>
  [...(bandRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])].find(
    button => button.textContent?.trim() === arrow
  ) ?? null

const counter = () => (bandRoot()?.textContent ?? '').match(/\d+(?:\/\d+)?/g) ?? []

const step = (arrow: string) => {
  const button = stepButton(arrow)

  expect(button, `the ${arrow} step button must be rendered`).not.toBeNull()
  act(() => {
    button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

const hoverAndDraw = (id: string) => {
  h.hover(id)
  h.nextFrame()
}

// Pins the hovered card: the band then stays on that card whatever the pointer does.
const hoverAndPin = (id: string) => {
  hoverAndDraw(id)
  h.pressKey('p')
  h.nextFrame()
}

describe('kanban dashboard plugin: navigation band stays inside the visible lane', () => {
  it('pulls the band back inside the visible right edge when the card sits past it', async () => {
    await open(rightBoard(), { t_s: at(0), t_x: at(1), t_r: at(2) }, 100, 0)

    hoverAndPin('t_s')

    // Natural spot is the card's right edge minus the band (82). 82 + 28 > 0 + 100, so the band sits at 100 - 28.
    expectBandX(100 - BAND_W, 'the card right edge is past the visible right edge')
  })

  it('pulls the band back inside the visible left edge when the card sits before it after a scroll', async () => {
    await open(rightBoard(), { t_s: at(0), t_x: at(1), t_r: ABOVE(2) }, 350, 240)

    hoverAndPin('t_s')

    // Natural spot is the card's right edge minus the band (82), which is before the scrolled left edge (240).
    expectBandX(240, 'the card right edge is before the visible left edge')
  })

  it('keeps the band against the card when there is room for it', async () => {
    await open(rightBoard(), { t_s: at(0), t_x: at(1), t_r: ABOVE(2) })

    hoverAndPin('t_s')

    expectBandX(cardRight(0) - BAND_W, 'the band sits inside the card, flush with its right edge')
  })

  it('follows a horizontal scroll of the lane: the band moves to the new visible edge', async () => {
    await open(rightBoard(), { t_s: at(0), t_x: at(1), t_r: ABOVE(2) }, 100, 100)

    hoverAndPin('t_s')

    expectBandX(100, 'before the scroll the band is pulled to the visible left edge at 100')

    setLaneWindow(100, 0)
    act(() => {
      document.querySelector('.hermes-kanban-columns')!.dispatchEvent(new Event('scroll'))
    })
    h.nextFrame()

    expectBandX(100 - BAND_W, 'after the scroll the card right edge is past the visible right edge')
  })

  it('keeps the band at the visible left edge when the window is narrower than the band', async () => {
    await open(rightBoard(), { t_s: at(0), t_x: at(1), t_r: ABOVE(2) }, 20, 200)

    hoverAndPin('t_s')

    expectBandX(200, 'the window is narrower than the band: the band stays at the visible left edge')
  })

  it('steps through the linked cards from a band pulled back inside the visible edge', async () => {
    await open(
      boardOf(
        [
          ['ready', ['t_a', 't_b']],
          ['running', ['t_s']]
        ],
        [
          ['t_a', 't_s'],
          ['t_b', 't_s']
        ]
      ),
      { t_a: at(0, 10), t_b: at(0, 90), t_s: at(1) },
      350,
      240
    )

    hoverAndDraw('t_s')
    expect(counter(), 'both linked cards are off screen on the left: the counter reads the total').toEqual(['2'])

    step(UP)

    expect(counter(), 'the up step from the pulled-back band must select the lower card of the column: 2/2').toEqual(['2/2'])
  })
})
