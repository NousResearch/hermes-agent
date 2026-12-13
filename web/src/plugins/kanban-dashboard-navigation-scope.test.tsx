// @vitest-environment jsdom
/**
 * The navigation band follows the drawn scope, on the REAL dashboard kanban plugin bundle.
 *
 * The band lists the cards the drawn edges reach: the direct parents and children in the `direct`
 * scope, every member joined by an edge of the group in the `cluster` scope. A scope switch reuses
 * the measure of the hover and leaves a frozen list alone. The assertions read the DOM only.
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

const COLUMNS: [string, string[]][] = [
  ['ready', ['t_q', 't_p']],
  ['running', ['t_s', 't_b']],
  ['review', ['t_a']],
  ['done', ['t_y', 't_x']]
]

// The group of s: p feeds s, s feeds a, a feeds b, and q feeds p. p and a are direct relatives of
// s; q (grand-parent) and b (grandchild) are indirect. x and y are linked to each other, outside it.
const LINKS: [string, string][] = [
  ['t_s', 't_a'],
  ['t_a', 't_b'],
  ['t_p', 't_s'],
  ['t_q', 't_p'],
  ['t_y', 't_x']
]

const groupBoard = () => boardOf(COLUMNS, LINKS)

// A cycle back to the source: a feeds s.
const cycleBoard = () => boardOf(COLUMNS, [...LINKS, ['t_a', 't_s']])

// s feeds a, a feeds b, p feeds s: one indirect member only, so b can lie on screen alone.
const chainBoard = () =>
  boardOf(
    [
      ['ready', ['t_p']],
      ['running', ['t_s', 't_b']],
      ['review', ['t_a']]
    ],
    [
      ['t_s', 't_a'],
      ['t_a', 't_b'],
      ['t_p', 't_s']
    ]
  )

// Reading order of the group off screen: p (col 0, above), q (col 0, below), b (col 1, below),
// a (col 2, above). The source s sits in column 1, on screen.
const groupRects = (): Record<string, Rect> => ({
  t_s: rect(210, 300),
  t_p: ABOVE(10),
  t_q: BELOW(10),
  t_b: BELOW(210),
  t_a: ABOVE(410),
  t_x: ABOVE(610),
  t_y: BELOW(610)
})

const chainRects = (): Record<string, Rect> => ({
  t_s: rect(210, 300),
  t_p: ABOVE(10),
  t_a: ABOVE(410),
  t_b: rect(210, 10)
})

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

async function open(board: unknown, rects: Record<string, Rect>, mode = 'hover') {
  h.setConfig({ render_markdown: true, dependency_lines: mode })
  h.setBoard(board)
  h.setRects(rects)
  await h.renderPlugin()
}

const hoverAndDraw = (id: string) => {
  h.hover(id)
  h.nextFrame()
}

// The one band of the page.
const band = (): HTMLElement => {
  const el = document.querySelector<HTMLElement>('[data-kanban-edges-nav]')

  expect(el, 'a navigation band must be shown').not.toBeNull()

  return el!
}

const counter = () => (band().textContent ?? '').match(/\d+(?:\/\d+)?/g) ?? []

const carrier = () => band().getAttribute('data-nav-card')

const stepButton = (arrow: string) =>
  [...band().querySelectorAll<HTMLButtonElement>('button')].find(b => b.textContent?.trim() === arrow) ?? null

const step = (arrow: string) => {
  const button = stepButton(arrow)

  expect(button, `the ${arrow} step button must be rendered`).not.toBeNull()
  act(() => {
    button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

/** Presses the band's `arrow` step until it has no card left in that direction; returns the cards it selected. */
const walk = (arrow: string) => {
  const seen: string[] = []

  for (let i = 0; i < 8; i++) {
    const button = stepButton(arrow)

    expect(button, `the ${arrow} step button must be rendered`).not.toBeNull()

    if (button!.disabled) {
      break
    }

    act(() => {
      button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
    })
    seen.push(carrier() ?? '')
  }

  return seen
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

/** Escape drops the pin and the held list, so the band sits on the source again. */
const backToSource = () => {
  h.pressKey('Escape')

  expect(carrier(), 'precondition: Escape puts the band back on the source').toBe('t_s')
}

const scopeSwitch = () => document.querySelector<HTMLButtonElement>('[data-kanban-edges-scope]')

const toggleScope = () => {
  h.pressKey('g')

  expect(scopeSwitch()?.getAttribute('aria-pressed'), 'precondition: the scope switch moved to the group').toBe(
    'true'
  )
}

const dimmedPath = (parent: string, child: string) =>
  `path[data-parent="${parent}"][data-child="${child}"][data-dimmed="true"]`

describe('kanban dashboard plugin: the navigation band follows the drawn scope', () => {
  it('the direct scope lists the parents and children of the shown card only', async () => {
    await open(groupBoard(), groupRects())
    hoverAndDraw('t_s')

    expect(counter(), 'direct scope: the two direct relatives off screen').toEqual(['2'])

    step(DOWN)
    expect(carrier(), 'the down step from the source goes to the direct child').toBe('t_a')
    expect(counter(), 'the counter names the position of the direct child').toEqual(['2/2'])

    step(UP)
    expect(carrier(), 'the up step from the child goes back to the direct parent').toBe('t_p')
    expect(counter(), 'the counter names the position of the direct parent').toEqual(['1/2'])
  })

  it('the cluster scope lists every group member off screen, indirect ones included', async () => {
    await open(groupBoard(), groupRects())
    hoverAndDraw('t_s')
    toggleScope()

    expect(counter(), 'cluster scope: the four group members off screen').toEqual(['4'])

    step(DOWN)
    expect(carrier(), 'the first card after the source is its indirect grandchild').toBe('t_b')
    expect(counter(), 'the band names the position of the grandchild').toEqual(['3/4'])

    step(DOWN)
    expect(carrier(), 'the next card after the grandchild is the direct child').toBe('t_a')
    expect(counter(), 'the band names the position of the direct child').toEqual(['4/4'])
  })

  it('the arrow keys step from the source to the group first and last card, and are consumed', async () => {
    await open(groupBoard(), groupRects())
    hoverAndDraw('t_s')
    toggleScope()

    expect(keyDown('ArrowDown'), 'the down step must consume the arrow key').toBe(true)
    expect(carrier(), 'the down arrow reaches the first card after the source, an indirect one').toBe('t_b')

    backToSource()

    expect(keyDown('ArrowUp'), 'the up step must consume the arrow key').toBe(true)
    expect(carrier(), 'the up arrow reaches the last card before the source, an indirect one').toBe('t_q')
  })

  it('a card outside the group stays out of the band, even when its link is drawn dimmed', async () => {
    await open(groupBoard(), groupRects(), 'always')
    hoverAndDraw('t_s')
    toggleScope()

    expect(
      document.querySelector(dimmedPath('t_y', 't_x')),
      'precondition: the link outside the group is drawn dimmed'
    ).not.toBeNull()

    const down = walk(DOWN)

    backToSource()

    const up = walk(UP)
    const listed = [...down, ...up]

    expect(listed.length, 'precondition: the band walks the cards of the group').toBeGreaterThan(0)
    expect(listed, `a card outside the group must never be listed, walked: ${listed.join(', ')}`).not.toContain('t_x')
    expect(listed, `a card outside the group must never be listed, walked: ${listed.join(', ')}`).not.toContain('t_y')
  })

  it('the source never appears in its own list, even when the group comes back to it', async () => {
    await open(cycleBoard(), groupRects())
    hoverAndDraw('t_s')
    toggleScope()

    expect(counter(), 'the cycle adds no member: the four other members are off screen').toEqual(['4'])

    const down = walk(DOWN)

    backToSource()

    const up = walk(UP)
    const listed = [...down, ...up]

    expect(listed, `the source must never be listed, walked: ${listed.join(', ')}`).not.toContain('t_s')
  })

  it('a group member on screen stays out of the band', async () => {
    await open(chainBoard(), chainRects())
    hoverAndDraw('t_s')
    toggleScope()

    expect(
      document.querySelector('path[data-parent="t_a"][data-child="t_b"]:not([data-dimmed])'),
      'precondition: the link to the on-screen member is drawn as an edge of the group'
    ).not.toBeNull()
    expect(counter(), 'the on-screen member adds nothing: the two off-screen members only').toEqual(['2'])

    step(DOWN)
    expect(carrier(), 'the down step goes to the direct child, not to the on-screen member').toBe('t_a')

    step(UP)
    expect(carrier(), 'the up step goes to the direct parent').toBe('t_p')
  })

  it('a scope switch updates the band without measuring the cards again', async () => {
    await open(groupBoard(), groupRects())
    hoverAndDraw('t_s')

    expect(counter(), 'precondition: the direct scope lists the two direct relatives').toEqual(['2'])

    h.rectCalls.mockClear()
    toggleScope()

    expect(counter(), 'the cluster scope lists the four group members off screen at once').toEqual(['4'])
    expect(h.rectCalls, 'a scope switch must reuse the measure of the hover').not.toHaveBeenCalled()
  })

  it('a frozen list keeps its cards and its position when the scope changes', async () => {
    await open(groupBoard(), groupRects())
    hoverAndDraw('t_s')
    step(DOWN)

    expect(carrier(), 'precondition: the first step selects the direct child').toBe('t_a')
    expect(counter(), 'precondition: the frozen list holds the two direct relatives').toEqual(['2/2'])

    h.rectCalls.mockClear()
    toggleScope()

    expect(carrier(), 'a frozen list keeps its selected card').toBe('t_a')
    expect(counter(), 'a frozen list keeps its total').toEqual(['2/2'])
    expect(h.rectCalls, 'a scope switch must not measure the cards again').not.toHaveBeenCalled()
  })
})
