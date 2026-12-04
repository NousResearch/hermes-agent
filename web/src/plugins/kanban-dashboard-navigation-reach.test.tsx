// @vitest-environment jsdom
/**
 * Reach of the off-screen controls: the zone that holds them spans the full height of the card,
 * the pointer can cross the whole zone without losing them, and the zone flags when its card is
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
type Side = 'left' | 'right'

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
// columns to the right, below the band: both are off screen and listed on the right side of A.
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

const zoneOf = (side: Side) => document.querySelector<HTMLElement>(`[data-kanban-edges-nav="${side}"]`)

// jsdom does not match the camelCase SVG tag name in `closest`, so the ancestor is found by local name.
const zoneFrame = (side: Side) => {
  const zone = zoneOf(side)
  expect(zone, `the ${side} zone must be rendered`).not.toBeNull()
  let frame: Element | null = zone!.parentElement
  while (frame && frame.localName.toLowerCase() !== 'foreignobject') frame = frame.parentElement
  expect(frame, `the ${side} zone must sit inside a foreignObject of the edge layer`).not.toBeNull()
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
  // The zone takes the card's full height, from its top edge to its bottom edge.
  it('spans the full height of a 50 px card, from its top edge', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')

    const frame = zoneFrame('right')
    expect(frame.getAttribute('y'), 'the zone must start at the top edge of card A (y = 300)').toBe('300')
    expect(frame.getAttribute('height'), 'the zone must be as tall as card A (50 px)').toBe('50')
  })

  it('follows the height of a taller card: 80 px here', async () => {
    await open(twoCardBoard(), {
      A: { left: 10, top: 300, right: 110, bottom: 380 },
      C: ABOVE(200),
      D: BELOW(400)
    })
    hoverAndDraw('A')

    const frame = zoneFrame('right')
    expect(frame.getAttribute('y'), 'the zone must start at the top edge of card A (y = 300)').toBe('300')
    expect(frame.getAttribute('height'), 'the zone must be as tall as card A (80 px)').toBe('80')
  })

  // The pointer crosses from the card onto the zone, anywhere on the zone: the controls and the arrows stay.
  it('keeps the controls and the arrows when the pointer moves from the card onto the zone', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')
    const zone = zoneOf('right')
    expect(zone, 'precondition: the right zone is shown for hovered A').not.toBeNull()

    moveBetween(cardEl('A'), zone!)
    h.nextFrame()

    expect(zoneOf('right'), 'the right zone must still be rendered after the pointer moved onto it').not.toBeNull()
    expect(h.pathPairs(), 'the arrows from A must stay drawn after the pointer moved onto the zone').toEqual(['A>C', 'A>D'])
  })

  it('keeps the controls when the pointer moves from the card onto a part of the zone other than the controls', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')
    const zone = zoneOf('right')
    const counterPart = zone?.querySelector<HTMLElement>('.hermes-kanban-edges-nav-count') ?? null
    expect(counterPart, 'precondition: the counter is rendered inside the zone').not.toBeNull()

    moveBetween(cardEl('A'), counterPart!)
    h.nextFrame()

    expect(zoneOf('right'), 'the right zone must still be rendered when the pointer is on its counter').not.toBeNull()
    expect(h.pathPairs(), 'the arrows from A must stay drawn when the pointer is on a part of the zone').toEqual(['A>C', 'A>D'])
  })

  it('removes the controls when the pointer leaves the zone for empty space and the card is not pinned', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')
    const zone = zoneOf('right')
    expect(zone, 'precondition: the right zone is shown for hovered A').not.toBeNull()

    moveBetween(zone!, document.body)
    h.nextFrame()

    expect(zoneOf('right'), 'the right zone must be removed once the pointer leaves for empty space').toBeNull()
    expect(h.pathPairs(), 'the arrows must be removed once the pointer leaves for empty space').toEqual([])
  })

  // The zone marks itself as reached only while its card is hovered.
  it('marks the zone as reached while its card is hovered', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')

    expect(zoneOf('right')?.getAttribute('data-reach'), 'the zone of a hovered card must carry data-reach="hover"').toBe('hover')
  })

  it('drops the reach marker when the card stays pinned but is no longer hovered', async () => {
    await open(twoCardBoard(), { A: rect(10, 300), C: ABOVE(200), D: BELOW(400) })
    hoverAndDraw('A')
    h.pressKey('p')
    h.nextFrame()
    expect(pinnedIds(), 'precondition: P pins the hovered card A').toEqual(['A'])

    h.leave('A')
    h.nextFrame()

    expect(zoneOf('right'), 'the pinned card A must keep its right zone when no longer hovered').not.toBeNull()
    expect(
      zoneOf('right')?.hasAttribute('data-reach'),
      'the zone must not carry the reach marker once its card is no longer hovered'
    ).toBe(false)
  })
})
