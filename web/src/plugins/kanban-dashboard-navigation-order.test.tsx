// @vitest-environment jsdom
/**
 * Order of the off-screen targets in reading order, the reset when the shown card changes and the pin kept
 * by a press on a pinned card, on the REAL dashboard kanban plugin bundle.
 *
 * Complements `kanban-dashboard-navigation.test.tsx` with cases it does not cover. The
 * assertions read the DOM only: the controls, their counters, the pin and the focused arrow.
 */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { installKanbanHarness } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

const UP = '\u2191'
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

// S sits in column 3, after all its linked cards in reading order. Its linked cards are Z in column 0,
// X1 above and X2 below in column 2.
const linkedBeforeBoard = () =>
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

// A has two targets after it in reading order (C in column 1, D in column 2), B has two of its own (E, F).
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

const bandRoot = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')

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

const pinnedIds = () =>
  [...document.querySelectorAll<HTMLElement>('[data-task-id][data-pinned="true"]')].map(el => el.getAttribute('data-task-id'))

const focusedPaths = () =>
  [...document.querySelectorAll<SVGPathElement>('path[data-focused="true"]')].map(p => `${p.dataset.parent}>${p.dataset.child}`)

const lastScrollEl = () => scrolls[scrolls.length - 1]?.el

describe('kanban dashboard plugin: reading order of the targets and reset of the list', () => {
  // Up from the source walks the reading order backwards: the nearest card first, then the one before it.
  it('steps up from the source through the reading order, then stops at the first card with no wrap', async () => {
    await open(linkedBeforeBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })
    hoverAndDraw('S')

    const expected: [string, string][] = [
      ['X2', '3/3'],
      ['X1', '2/3'],
      ['Z', '1/3']
    ]
    for (const [id, position] of expected) {
      step(UP)
      expect(lastScrollEl(), `the up step must select ${id}`).toBe(h.cardOf(id))
      expect(counter(), `the counter must read ${position} after selecting ${id}`).toEqual([position])
    }
    expect(stepButton(UP)?.disabled, 'at the first card of the reading order the up step is disabled: no wrap').toBe(true)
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
    step(DOWN)
    expect(counter(), 'precondition: A has its cycle started, the counter reads 1/2').toEqual(['1/2'])

    hoverAndDraw('B')
    h.pressKey('p')
    h.nextFrame()

    expect(pinnedIds(), 'the pinned card is now B').toContain('B')
    expect(counter(), 'B shows its own two targets with no selection: the counter reads the total alone').toEqual(['2'])
    expect(focusedPaths(), 'no arrow is focused after the card changed').toEqual([])
  })

  // A press on a step button of a pinned card keeps the pin on that card.
  it('keeps the pin on the hovered card when a down step is pressed on it', async () => {
    await open(twoCardBoard(), {
      A: rect(10, 300),
      B: rect(10, 500),
      C: ABOVE(200),
      D: BELOW(400),
      E: ABOVE(600),
      F: BELOW(600)
    })
    hoverAndDraw('A')
    h.pressKey('p')
    h.nextFrame()
    expect(pinnedIds(), 'precondition: P pins the hovered A').toEqual(['A'])

    step(DOWN)

    expect(pinnedIds(), 'a down step on the pinned A must keep the pin on A, neither removed nor toggled').toEqual(['A'])
  })
})
