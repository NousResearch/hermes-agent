// @vitest-environment jsdom
/**
 * One reading order for the linked cards off screen, on the REAL dashboard kanban plugin bundle.
 *
 * Reading order: linked cards sorted by column index, then by top. Down steps forward through that
 * list, up steps back, with no wrap at either end. One navigation band, on the right edge of its
 * carrier. ArrowUp and ArrowDown do what the buttons do. The assertions read the DOM only.
 */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { installKanbanHarness } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

const DOWN = '\u2193'
const UP = '\u2191'

// The lane band spans 0..2000 in content coordinates: a top of -300 or 2100 puts a card outside it.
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

// Source S in column 1. Linked cards: A (col 0, top), B (col 0, bottom), C (col 1, above S),
// D (col 1, below S), E (col 2, top), F (col 3, bottom). Reading order L = [A, B, C, D, E, F], p = 3.
const readingBoard = () =>
  boardOf(
    [
      ['ready', ['A', 'B']],
      ['running', ['S', 'C', 'D']],
      ['review', ['E']],
      ['done', ['F']]
    ],
    [
      ['A', 'S'],
      ['B', 'S'],
      ['S', 'C'],
      ['S', 'D'],
      ['E', 'S'],
      ['S', 'F']
    ]
  )

const readingRects = (): Record<string, Rect> => ({
  S: rect(210, 300),
  A: ABOVE(10),
  B: BELOW(10),
  C: ABOVE(210),
  D: BELOW(210),
  E: ABOVE(410),
  F: BELOW(610)
})

// Column index of each card in readingBoard(): the band's right edge is 200 * col + 82.
const COLUMN: Record<string, number> = { A: 0, B: 0, S: 1, C: 1, D: 1, E: 2, F: 3 }
const rightEdgeX = (id: string) => 200 * COLUMN[id] + 82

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

// The one band of the page. Its single-band rule is checked in its own case.
const band = (): HTMLElement => {
  const el = document.querySelector<HTMLElement>('[data-kanban-edges-nav]')

  expect(el, 'a navigation band must be shown').not.toBeNull()

  return el!
}

const bandCount = () => document.querySelectorAll('[data-kanban-edges-nav]').length

const stepButton = (arrow: string) =>
  [...band().querySelectorAll<HTMLButtonElement>('button')].find(b => b.textContent?.trim() === arrow) ?? null

const counter = () => (band().textContent ?? '').match(/\d+(?:\/\d+)?/g) ?? []

const step = (arrow: string) => {
  const button = stepButton(arrow)
  expect(button, `the ${arrow} step button must be rendered`).not.toBeNull()
  act(() => {
    button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

// Dispatches a keydown and returns defaultPrevented, so a handled key is told from an ignored one.
// A real arrow key carries its physical code too; the product reads the arrows from it.
const keyDown = (key: string, target: EventTarget = document.body): boolean => {
  let event: KeyboardEvent | null = null
  act(() => {
    event = new KeyboardEvent('keydown', { code: key, key, bubbles: true, cancelable: true })
    target.dispatchEvent(event)
  })
  return event!.defaultPrevented
}

const pinnedIds = () =>
  [...document.querySelectorAll<HTMLElement>('[data-task-id][data-pinned="true"]')].map(el =>
    el.getAttribute('data-task-id')
  )

const focusedPaths = () =>
  [...document.querySelectorAll<SVGPathElement>('path[data-focused="true"]')].map(p => `${p.dataset.parent}>${p.dataset.child}`)

const lastScrollId = () => scrolls[scrolls.length - 1]?.el.getAttribute('data-task-id') ?? null

const liveTexts = () => [...document.querySelectorAll<HTMLElement>('[aria-live="polite"]')].map(el => el.textContent)

describe('kanban dashboard plugin: linked cards off screen follow one reading order', () => {
  // The order, the end of each direction and the counter.
  it('down from the source visits D, E, F in reading order, then stops with no wrap', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')

    expect(counter(), 'on the source the counter shows the total of the reading order').toEqual(['6'])

    for (const [id, position] of [
      ['D', '4/6'],
      ['E', '5/6'],
      ['F', '6/6']
    ] as const) {
      step(DOWN)
      expect(lastScrollId(), `the down step must select ${id}`).toBe(id)
      expect(counter(), `the counter must read ${position} on ${id}`).toEqual([position])
    }

    const before = scrolls.length
    expect(stepButton(DOWN)?.disabled, 'the down step is disabled on the last card: no wrap').toBe(true)
    expect(scrolls.length, 'a press on the disabled down step scrolls nothing').toBe(before)
  })

  it('up from the source visits C, B, A in reading order, then stops at the first card', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')

    for (const [id, position] of [
      ['C', '3/6'],
      ['B', '2/6'],
      ['A', '1/6']
    ] as const) {
      step(UP)
      expect(lastScrollId(), `the up step must select ${id}`).toBe(id)
      expect(counter(), `the counter must read ${position} on ${id}`).toEqual([position])
    }

    const before = scrolls.length
    expect(stepButton(UP)?.disabled, 'the up step is disabled on the first card: no wrap').toBe(true)
    expect(scrolls.length, 'a press on the disabled up step scrolls nothing').toBe(before)
  })

  // Up from D goes to C, the card before D in the reading order, not back to the source.
  it('up from D goes to C, the card before D in the reading order, not back to the source', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')

    step(DOWN)
    expect(lastScrollId(), 'precondition: down from the source selects D').toBe('D')

    step(UP)

    expect(lastScrollId(), 'up from D must select C, the previous card of the reading order').toBe('C')
    expect(counter(), 'the counter must read 3/6 on C').toEqual(['3/6'])
  })

  // Down, down, then up from E: the list holds D, E, D.
  it('down, down, up from the source visits D, E, then D', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    step(DOWN)
    step(DOWN)
    expect(lastScrollId(), 'precondition: two down steps reach E').toBe('E')

    step(UP)

    expect(lastScrollId(), 'up from E must select D, the card before E').toBe('D')
    expect(counter(), 'the counter must read 4/6 on D').toEqual(['4/6'])
  })

  // Every linked card is before the source: down has nothing to step to, from the source itself.
  it('down on the source is disabled when every linked card comes before it in reading order', async () => {
    const before = boardOf(
      [
        ['ready', ['A', 'B']],
        ['running', ['S']]
      ],
      [
        ['A', 'S'],
        ['B', 'S']
      ]
    )
    await open(before, { S: rect(210, 300), A: ABOVE(10), B: BELOW(10) })
    hoverAndDraw('S')

    expect(stepButton(DOWN)?.disabled, 'the down step is disabled on the source when no linked card comes after it').toBe(true)
  })

  // E is the selected card (5/6) when it leaves the board: its place is kept, so down reaches F.
  const withoutE = () =>
    boardOf(
      [
        ['ready', ['A', 'B']],
        ['running', ['S', 'C', 'D']],
        ['done', ['F']]
      ],
      [
        ['A', 'S'],
        ['B', 'S'],
        ['S', 'C'],
        ['S', 'D'],
        ['S', 'F']
      ]
    )

  it('after the selected card leaves the board, down goes to the card that followed it', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    step(DOWN)
    step(DOWN)
    expect(lastScrollId(), 'precondition: two down steps reach E').toBe('E')

    h.setBoard(withoutE())
    await h.refresh()
    h.nextFrame()

    step(DOWN)
    expect(lastScrollId(), 'down after E left the board must select F, the card that followed it').toBe('F')
  })

  it('after the selected card leaves the board, up goes to the card that preceded it', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    step(DOWN)
    step(DOWN)
    expect(lastScrollId(), 'precondition: two down steps reach E').toBe('E')

    h.setBoard(withoutE())
    await h.refresh()
    h.nextFrame()

    step(UP)
    expect(lastScrollId(), 'up after E left the board must select D, the card that preceded it').toBe('D')
  })

  // Back to the source by the counter, then down goes to D (not C).
  it('clicking the counter after two up steps returns to the source, and the next down goes to D', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    step(UP)
    step(UP)
    expect(lastScrollId(), 'precondition: two up steps reach B').toBe('B')

    const back = band().querySelector<HTMLButtonElement>('button.hermes-kanban-edges-nav-count')
    expect(back, 'on a target the counter is the way back to the source').not.toBeNull()
    act(() => {
      back!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
    })

    expect(counter(), 'back on the source the counter shows the total again').toEqual(['6'])
    expect(lastScrollId(), 'the return scrolls the source into view').toBe('S')

    step(DOWN)
    expect(lastScrollId(), 'after the return the next down step goes to D, not to C').toBe('D')
  })

  it('the O key returns to the source, and the next down step goes to D', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    step(UP)
    step(UP)

    keyDown('o')
    h.nextFrame()

    expect(counter(), 'the O key puts the counter back on the total').toEqual(['6'])
    step(DOWN)
    expect(lastScrollId(), 'after O the next down step goes to D, not to C').toBe('D')
  })

  // One band, on the right edge of the carrier, on the source and on every target.
  it('keeps one band on the right edge of its carrier, on the source and on every target', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')

    expect(bandCount(), 'on the source there is one band, not one per side').toBe(1)
    expect(band().parentElement?.getAttribute('x'), 'on the source the band sits on the right edge of S').toBe(
      String(rightEdgeX('S'))
    )

    for (const id of ['D', 'E', 'F']) {
      step(DOWN)
      expect(lastScrollId(), `precondition: down steps reach ${id}`).toBe(id)
      expect(bandCount(), `on ${id} there is one band`).toBe(1)
      expect(band().parentElement?.getAttribute('x'), `the band sits on the right edge of ${id}`).toBe(
        String(rightEdgeX(id))
      )
    }

    for (const id of ['E', 'D', 'C', 'B', 'A']) {
      step(UP)
      expect(lastScrollId(), `precondition: up steps reach ${id}`).toBe(id)
      expect(bandCount(), `on ${id} there is one band`).toBe(1)
      expect(band().parentElement?.getAttribute('x'), `the band sits on the right edge of ${id}`).toBe(
        String(rightEdgeX(id))
      )
    }
  })

  // Arrow keys do what the buttons do; the first press pins the hovered card.
  it('ArrowDown on the hovered card pins the source, steps to D, and marks the key as handled', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')

    const prevented = keyDown('ArrowDown')

    expect(prevented, 'the handled arrow key must call preventDefault').toBe(true)
    expect(pinnedIds(), 'the first arrow step pins the hovered source').toEqual(['S'])
    expect(lastScrollId(), 'ArrowDown goes to D, as the down button does').toBe('D')
    expect(counter(), 'the counter reads 4/6 on D').toEqual(['4/6'])
  })

  it('ArrowUp on the hovered card selects C, the card before the source', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')

    const prevented = keyDown('ArrowUp')

    expect(prevented, 'the handled arrow key must call preventDefault').toBe(true)
    expect(lastScrollId(), 'ArrowUp goes to C, as the up button does').toBe('C')
    expect(counter(), 'the counter reads 3/6 on C').toEqual(['3/6'])
  })

  it('an arrow key with no card hovered or pinned is not handled: defaultPrevented stays false', async () => {
    await open(readingBoard(), readingRects())

    expect(keyDown('ArrowDown'), 'with no card hovered the arrow key must not be prevented').toBe(false)
    expect(scrolls.length, 'with no card hovered nothing scrolls').toBe(0)
  })

  it('an arrow key on a hovered card with no off-screen linked card is not handled', async () => {
    const onScreen: Record<string, Rect> = {
      S: rect(210, 300),
      A: rect(10, 10),
      B: rect(10, 90),
      C: rect(210, 10),
      D: rect(210, 90),
      E: rect(410, 10),
      F: rect(610, 90)
    }
    await open(readingBoard(), onScreen)
    hoverAndDraw('S')

    expect(document.querySelectorAll('[data-kanban-edges-nav]').length, 'precondition: nothing is off screen').toBe(0)
    expect(keyDown('ArrowDown'), 'with an empty list the arrow key must not be prevented').toBe(false)
  })

  it('an arrow key typed in a text field is left alone', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    const input = document.createElement('input')
    document.body.appendChild(input)

    const prevented = keyDown('ArrowDown', input)

    input.remove()
    expect(prevented, 'an arrow key in a text field must not be prevented').toBe(false)
    expect(scrolls.length, 'an arrow key in a text field scrolls nothing').toBe(0)
  })

  it('an arrow key with a dialog open is left alone', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    const dialog = document.createElement('div')
    dialog.setAttribute('role', 'dialog')
    document.body.appendChild(dialog)

    const prevented = keyDown('ArrowDown')

    dialog.remove()
    expect(prevented, 'with a dialog open the arrow key must not be prevented').toBe(false)
    expect(scrolls.length, 'with a dialog open nothing scrolls').toBe(0)
  })

  // English texts, named by position, and the keys hint.
  it('names the buttons and the band in English, with the position', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    expect(band().getAttribute('aria-label'), 'the band group is named in English, without a side').toBe(
      'Linked cards off screen'
    )

    step(DOWN)

    expect(stepButton(DOWN)?.getAttribute('aria-label'), 'the next button names its position').toBe(
      'Next linked card (4 of 6)'
    )
    expect(stepButton(UP)?.getAttribute('aria-label'), 'the previous button names its position').toBe(
      'Previous linked card (4 of 6)'
    )
  })

  it('declares ArrowUp, ArrowDown and O on the buttons and the counter', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    step(DOWN)

    expect(stepButton(DOWN)?.getAttribute('aria-keyshortcuts'), 'the down step declares the ArrowDown key').toBe('ArrowDown')
    expect(stepButton(UP)?.getAttribute('aria-keyshortcuts'), 'the up step declares the ArrowUp key').toBe('ArrowUp')
    expect(
      band().querySelector('button.hermes-kanban-edges-nav-count')?.getAttribute('aria-keyshortcuts'),
      'the counter of a target declares the O key that returns to the source'
    ).toBe('O')
  })

  it('the keys hint names the arrows and the return key in English', async () => {
    await open(readingBoard(), readingRects())

    expect(document.querySelector('.hermes-kanban-edges-hint')?.textContent, 'the keys hint in English').toBe(
      'Hover a card and press P to pin its lines; G shows the whole group; \u2191/\u2193 step through linked cards off screen; O returns to the source card; Esc releases the pin.'
    )
  })
})

// Guards: what the reading order does not change. Every case below holds on the current code too.
// The board puts every off-screen target on the right of S, so the old side split and the new order agree.
describe('kanban dashboard plugin: the announce, the focused arrow and the held list are unchanged', () => {
  const oneSideBoard = () =>
    boardOf(
      [
        ['ready', ['S', 'C', 'D']],
        ['running', ['E', 'F']]
      ],
      [
        ['S', 'C'],
        ['S', 'D'],
        ['S', 'E'],
        ['S', 'F']
      ]
    )

  const oneSideRects = (): Record<string, Rect> => ({
    S: rect(10, 300),
    C: ABOVE(10),
    D: BELOW(10),
    E: ABOVE(210),
    F: BELOW(210)
  })

  it('the live region announces the position and the title of the card a step selects', async () => {
    await open(oneSideBoard(), oneSideRects())
    hoverAndDraw('S')

    step(DOWN)

    const id = lastScrollId()
    const [position] = counter()
    expect(id, 'a down step selects one of the four targets').not.toBeNull()
    expect(liveTexts(), 'the live region names the selected card with its position').toContain(
      `${position!.split('/')[0]} of 4: ${id}`
    )
  })

  it('the arrow of the selected card is focused, and only that one', async () => {
    await open(oneSideBoard(), oneSideRects())
    hoverAndDraw('S')

    step(DOWN)

    expect(focusedPaths(), 'exactly the edge to the selected card is focused').toEqual([`S>${lastScrollId()}`])
  })

  it('releasing the pin with Escape resets the held list to the total', async () => {
    await open(oneSideBoard(), oneSideRects())
    hoverAndDraw('S')
    step(DOWN)

    keyDown('Escape')
    h.nextFrame()

    expect(pinnedIds(), 'Escape releases the pin').toEqual([])
    expect(counter(), 'after the release the counter reads the total alone').toEqual(['4'])
    expect(focusedPaths(), 'after the release no arrow is focused').toEqual([])
  })

  it('a board reload starts the held list again', async () => {
    await open(oneSideBoard(), oneSideRects())
    hoverAndDraw('S')
    step(DOWN)

    await h.refresh()
    h.nextFrame()

    expect(counter(), 'after a reload the counter reads the total alone').toEqual(['4'])
    expect(focusedPaths(), 'after a reload no arrow is focused').toEqual([])
  })
})

// An arrow key at either end of the reading order is consumed, and it moves nothing.
describe('kanban dashboard plugin: an arrow key at either end of the reading order is consumed', () => {
  it('ArrowDown on the last card of the reading order is consumed and scrolls nothing', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    for (const id of ['D', 'E', 'F']) {
      expect(keyDown('ArrowDown'), `precondition: the down key reaches ${id}`).toBe(true)
    }
    expect(lastScrollId(), 'precondition: the held list ends on F').toBe('F')

    const before = scrolls.length
    const prevented = keyDown('ArrowDown')

    expect(prevented, 'a down key on the last card must call preventDefault').toBe(true)
    expect(scrolls.length, 'a down key on the last card must scroll nothing').toBe(before)
    expect(lastScrollId(), 'the selected card stays F').toBe('F')
    expect(counter(), 'the counter stays 6/6 on F').toEqual(['6/6'])
  })

  it('ArrowUp on the first card of the reading order is consumed and scrolls nothing', async () => {
    await open(readingBoard(), readingRects())
    hoverAndDraw('S')
    for (const id of ['C', 'B', 'A']) {
      expect(keyDown('ArrowUp'), `precondition: the up key reaches ${id}`).toBe(true)
    }
    expect(lastScrollId(), 'precondition: the held list starts at A').toBe('A')

    const before = scrolls.length
    const prevented = keyDown('ArrowUp')

    expect(prevented, 'an up key on the first card must call preventDefault').toBe(true)
    expect(scrolls.length, 'an up key on the first card must scroll nothing').toBe(before)
    expect(lastScrollId(), 'the selected card stays A').toBe('A')
    expect(counter(), 'the counter stays 1/6 on A').toEqual(['1/6'])
  })

  it('ArrowDown on a source with no linked card after it is consumed and moves nothing', async () => {
    const before = boardOf(
      [
        ['ready', ['A', 'B']],
        ['running', ['S']]
      ],
      [
        ['A', 'S'],
        ['B', 'S']
      ]
    )
    await open(before, { S: rect(210, 300), A: ABOVE(10), B: BELOW(10) })
    hoverAndDraw('S')

    expect(document.querySelectorAll('[data-kanban-edges-nav]').length, 'precondition: the band is shown').toBe(1)
    const scrollsBefore = scrolls.length
    const counterBefore = counter()

    const prevented = keyDown('ArrowDown')

    expect(prevented, 'a down key on the source with nothing after it must call preventDefault').toBe(true)
    expect(scrolls.length, 'the down key on that source must scroll nothing').toBe(scrollsBefore)
    expect(counter(), 'the down key on that source must not change the counter').toEqual(counterBefore)
  })
})
