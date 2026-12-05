// @vitest-environment jsdom
/**
 * Reach of the off-screen controls: the band that holds them spans the full height of the card,
 * the pointer can cross the whole band without losing them, and the band flags when its card is
 * hovered. Runs on the REAL dashboard kanban plugin bundle.
 *
 * Complements the navigation test files with cases they do not cover. The layout is simulated by the
 * shared harness; the assertions read the DOM only. Real target and font sizes are checked in a browser,
 * outside this file.
 */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { installKanbanHarness } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

// The lane band spans 0..2000 in content coordinates, so these sit outside it.
const rect = (left: number, top: number): Rect => ({ left, top, right: left + 100, bottom: top + 50 })
const ABOVE = (left: number) => rect(left, -300)
const BELOW = (left: number) => rect(left, 2100)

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

// A is hovered in column 0. Its two targets are C one column to the right, above the band, and D two
// columns to the right, below the band: both are off screen and listed in the band of A.
const twoCardBoard = () =>
  boardOf(
    [
      ['ready', ['A']],
      ['running', ['C']],
      ['review', ['D']]
    ],
    [
      ['A', 'C'],
      ['A', 'D']
    ]
  )

// Lane window: the plugin reads `clientWidth` and `scrollLeft` of the lane only.
const isLane = (el: Element) => el.classList.contains('hermes-kanban-columns')
const originalMatchMedia = window.matchMedia

beforeEach(() => {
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
      return isLane(this) ? 2000 : 0
    }
  })
  Object.defineProperty(HTMLElement.prototype, 'scrollLeft', {
    configurable: true,
    get() {
      return 0
    },
    set() {
      // the lane never scrolls in these tests
    }
  })
})

afterEach(() => {
  window.matchMedia = originalMatchMedia
  Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth')
  Reflect.deleteProperty(HTMLElement.prototype, 'scrollLeft')
})

async function open(board: unknown, rects: Record<string, Rect>) {
  h.setConfig({ render_markdown: true })
  h.setBoard(board)
  h.setRects(rects)
  await h.renderPlugin()
}

const hoverAndDraw = (id: string) => {
  h.hover(id)
  h.nextFrame()
}

const bandOf = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')

// jsdom does not match the camelCase SVG tag name in `closest`, so the ancestor is found by local name.
const bandFrame = () => {
  const band = bandOf()
  expect(band, 'the band must be rendered').not.toBeNull()
  let frame: Element | null = band!.parentElement
  while (frame && frame.localName.toLowerCase() !== 'foreignobject') frame = frame.parentElement
  expect(frame, 'the band must sit inside a foreignObject of the edge layer').not.toBeNull()
  return frame!
}

const pinnedIds = () =>
  [...document.querySelectorAll<HTMLElement>('[data-task-id][data-pinned="true"]')].map(el => el.getAttribute('data-task-id'))

// A pointer move from one element to another: the browser fires mouseout on the first.
const moveBetween = (from: Element, to: Element) => {
  act(() => {
    from.dispatchEvent(new MouseEvent('mouseout', { bubbles: true, relatedTarget: to }))
  })
}

const cardEl = (id: string) => {
  const el = h.cardOf(id)
  expect(el, `card ${id} must be rendered`).not.toBeNull()
  return el!
}

describe('kanban dashboard plugin: reach of the off-screen controls', () => {
  // The band takes the card's full height, from its top edge to its bottom edge.
  it('spans the full height of a 50 px card, from its top edge', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')

    const frame = bandFrame()
    expect(frame.getAttribute('y'), 'the band must start at the top edge of card A (y = 300)').toBe('300')
    expect(frame.getAttribute('height'), 'the band must be as tall as card A (50 px)').toBe('50')
  })

  it('follows the height of a taller card: 80 px here', async () => {
    await open(twoCardBoard(), {
      A: { left: 10, top: 300, right: 110, bottom: 380 },
      C: ABOVE(200),
      D: BELOW(400)
    })
    hoverAndDraw('A')

    const frame = bandFrame()
    expect(frame.getAttribute('y'), 'the band must start at the top edge of card A (y = 300)').toBe('300')
    expect(frame.getAttribute('height'), 'the band must be as tall as card A (80 px)').toBe('80')
  })

  // The pointer crosses from the card onto the band, anywhere on it: the controls and the arrows stay.
  it('keeps the controls and the arrows when the pointer moves from the card onto the band', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')
    const band = bandOf()
    expect(band, 'precondition: the band is shown for hovered A').not.toBeNull()

    moveBetween(cardEl('A'), band!)
    h.nextFrame()

    expect(bandOf(), 'the band must still be rendered after the pointer moved onto it').not.toBeNull()
    expect(h.pathPairs(), 'the arrows from A must stay drawn after the pointer moved onto the band').toEqual(['A>C', 'A>D'])
  })

  it('keeps the controls when the pointer moves from the card onto a part of the band other than the controls', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')
    const counterPart = bandOf()?.querySelector<HTMLElement>('.hermes-kanban-edges-nav-count') ?? null
    expect(counterPart, 'precondition: the counter is rendered inside the band').not.toBeNull()

    moveBetween(cardEl('A'), counterPart!)
    h.nextFrame()

    expect(bandOf(), 'the band must still be rendered when the pointer is on its counter').not.toBeNull()
    expect(h.pathPairs(), 'the arrows from A must stay drawn when the pointer is on a part of the band').toEqual(['A>C', 'A>D'])
  })

  it('removes the controls when the pointer leaves the band for empty space and the card is not pinned', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')
    const band = bandOf()
    expect(band, 'precondition: the band is shown for hovered A').not.toBeNull()

    moveBetween(band!, document.body)
    h.nextFrame()

    expect(bandOf(), 'the band must be removed once the pointer leaves for empty space').toBeNull()
    expect(h.pathPairs(), 'the arrows must be removed once the pointer leaves for empty space').toEqual([])
  })

  // The band marks itself as reached only while its card is hovered.
  it('marks the band as reached while its card is hovered', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')

    expect(bandOf()?.getAttribute('data-reach'), 'the band of a hovered card must carry data-reach="hover"').toBe('hover')
  })

  // The band takes the pointer as soon as it is shown, so the marker stays when the pinned card is no longer hovered.
  it('keeps the reach marker when the card stays pinned but is no longer hovered', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')
    h.pressKey('p')
    h.nextFrame()
    expect(pinnedIds(), 'precondition: P pins the hovered card A').toEqual(['A'])

    h.leave('A')
    h.nextFrame()

    expect(bandOf(), 'the pinned card A must keep its band when no longer hovered').not.toBeNull()
    expect(
      bandOf()?.hasAttribute('data-reach'),
      'the band must keep the reach marker once its card is no longer hovered: it takes the pointer as soon as it is shown'
    ).toBe(true)
  })
})
