// @vitest-environment jsdom
/**
 * Order of the off-screen targets on the left side, the reset when the shown card changes
 * and the pin kept by a press on a pinned card, on the REAL dashboard kanban plugin bundle.
 *
 * Complements `kanban-dashboard-navigation.test.tsx` with cases it does not cover. The
 * assertions read the DOM only: the controls, their counters, the pin and the focused arrow.
 */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { installKanbanHarness } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }
type Side = 'left' | 'right'

const DOWN = '\u2193'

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

// S sits in column 3. Its linked cards are Z in column 0 (above), X1 above and X2 below in column 2.
const leftBoard = () =>
  boardOf(
    [
      ['ready', ['Z']],
      ['running', ['U']],
      ['review', ['X1', 'X2']],
      ['done', ['S']]
    ],
    [
      ['Z', 'S'],
      ['X1', 'S'],
      ['X2', 'S']
    ]
  )

// A has two targets on its right (C in column 1, D in column 2), B has two of its own (E, F).
const twoCardBoard = () =>
  boardOf(
    [
      ['ready', ['A', 'B']],
      ['running', ['C']],
      ['review', ['D', 'E', 'F']]
    ],
    [
      ['A', 'C'],
      ['A', 'D'],
      ['B', 'E'],
      ['B', 'F']
    ]
  )

// Lane window: the plugin reads `clientWidth` and `scrollLeft` of the lane only.
const isLane = (el: Element) => el.classList.contains('hermes-kanban-columns')
let scrolls: { el: Element; options: unknown }[] = []
const originalScrollIntoView = Element.prototype.scrollIntoView
const originalMatchMedia = window.matchMedia

beforeEach(() => {
  scrolls = []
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
  Element.prototype.scrollIntoView = originalScrollIntoView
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

const controlRoot = (side: Side) => document.querySelector<HTMLElement>(`[data-kanban-edges-nav="${side}"]`)

const stepButton = (side: Side, arrow: string) =>
  [...(controlRoot(side)?.querySelectorAll<HTMLButtonElement>('button') ?? [])].find(
    button => button.textContent?.trim() === arrow
  ) ?? null

const counter = (side: Side) => (controlRoot(side)?.textContent ?? '').match(/\d+(?:\/\d+)?/g) ?? []

const step = (side: Side, arrow: string) => {
  const button = stepButton(side, arrow)
  expect(button, `the ${side} ${arrow} step button must be rendered`).not.toBeNull()
  act(() => {
    button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

const pinnedIds = () =>
  [...document.querySelectorAll<HTMLElement>('[data-task-id][data-pinned="true"]')].map(el => el.getAttribute('data-task-id'))

const focusedPaths = () =>
  [...document.querySelectorAll<SVGPathElement>('path[data-focused="true"]')].map(p => `${p.dataset.parent}>${p.dataset.child}`)

const lastScrollEl = () => scrolls[scrolls.length - 1]?.el

describe('kanban dashboard plugin: order of the left side and reset of the list', () => {
  // On the left side, the column nearest first, top to bottom inside a column, then the next column.
  it('steps down on the left side through the column 2 top to bottom, then column 0, then wraps to the head', async () => {
    await open(leftBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })
    hoverAndDraw('S')

    const expected: [string, string][] = [
      ['X1', '1/3'],
      ['X2', '2/3'],
      ['Z', '3/3'],
      ['X1', '1/3']
    ]
    for (const [id, position] of expected) {
      step('left', DOWN)
      expect(lastScrollEl(), `the down step must select ${id}`).toBe(h.cardOf(id))
      expect(counter('left'), `the counter must read ${position} after selecting ${id}`).toEqual([position])
    }
  })

  // The list is reset when the shown card changes.
  it('resets the cycle and the counter when another card is pinned', async () => {
    await open(twoCardBoard(), {
      A: rect(10, 300),
      B: rect(10, 500),
      C: ABOVE(200),
      D: BELOW(400),
      E: ABOVE(600),
      F: BELOW(600)
    })
    hoverAndDraw('A')
    step('right', DOWN)
    expect(counter('right'), 'precondition: A has its cycle started, the counter reads 1/2').toEqual(['1/2'])

    hoverAndDraw('B')
    h.pressKey('p')
    h.nextFrame()

    expect(pinnedIds(), 'the pinned card is now B').toContain('B')
    expect(counter('right'), 'B shows its own two targets with no selection: the counter reads the total alone').toEqual(['2'])
    expect(focusedPaths(), 'no arrow is focused after the card changed').toEqual([])
  })

  // A press on a step button of a pinned card keeps the pin on that card.
  it('keeps the pin on the hovered card when a down step is pressed on it', async () => {
    await open(leftBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })
    hoverAndDraw('S')
    h.pressKey('p')
    h.nextFrame()
    expect(pinnedIds(), 'precondition: P pins the hovered S').toEqual(['S'])

    step('left', DOWN)

    expect(pinnedIds(), 'a down step on the pinned S must keep the pin on S, neither removed nor toggled').toEqual(['S'])
  })
})
