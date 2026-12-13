// @vitest-environment jsdom
/**
 * Navigation to off-screen linked cards on the REAL dashboard kanban plugin
 * (`plugins/kanban/dashboard/dist/index.js`, evaluated as-is in jsdom).
 *
 * The shared harness simulates the layout: each card's rectangle comes from `setRects`, in viewport
 * coordinates. The lane window (`clientWidth`, `scrollLeft`) is set per test, and `scrollIntoView` is
 * recorded here. The assertions read the DOM only: the controls, their counters and labels, the pin,
 * the focused arrow, the detail drawer and the requests the plugin sends.
 */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { boardFixture, installKanbanHarness, RECTS } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

const UP = '\u2191'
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

// t_s is hovered. t_p and t_o share its column (t_p above the band, t_o below it), t_n is one column
// to the right, t_f two columns to the right. Every linked card is on the right side of t_s.
const sideBoard = () =>
  boardOf(
    [
      ['ready', ['t_s', 't_p', 't_o']],
      ['running', ['t_n']],
      ['review', ['t_f']]
    ],
    [
      ['t_s', 't_p'],
      ['t_s', 't_o'],
      ['t_s', 't_n'],
      ['t_s', 't_f']
    ]
  )
const sideRects = (over: Record<string, Rect>) =>
  ({
    t_s: rect(10, 300),
    t_p: ABOVE(10),
    t_o: BELOW(10),
    t_n: ABOVE(200),
    t_f: BELOW(400),
    ...over
  })

// Lane window: the plugin reads `clientWidth` and `scrollLeft` of the lane only, so the getters below
// answer for it and return 0 for every other element. They are removed after each test.
const isLane = (el: Element) => el.classList.contains('hermes-kanban-columns')
let laneWidth = 2000
let laneScroll = 0
const setLaneWindow = (width: number, scrollLeft = 0) => {
  laneWidth = width
  laneScroll = scrollLeft
}

let reducedMotion = false
let scrolls: { el: Element; options: unknown }[] = []
const originalScrollIntoView = Element.prototype.scrollIntoView
const originalMatchMedia = window.matchMedia

beforeEach(() => {
  laneWidth = 2000
  laneScroll = 0
  reducedMotion = false
  scrolls = []
  Element.prototype.scrollIntoView = function (this: Element, options?: unknown) {
    scrolls.push({ el: this, options })
  }
  window.matchMedia = ((query: string) => ({
    matches: reducedMotion && query.includes('prefers-reduced-motion'),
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

async function open(board: unknown = boardFixture(), rects: Record<string, Rect> = RECTS, config = {}) {
  h.setConfig({ render_markdown: true, ...config })
  h.setBoard(board)
  h.setRects(rects)
  await h.renderPlugin()
}

const hoverAndDraw = (id: string) => {
  h.hover(id)
  h.nextFrame()
}

const controlRoot = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')

const stepButton = (arrow: string) =>
  [...(controlRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])].find(
    button => button.textContent?.trim() === arrow
  ) ?? null

const counter = () => (controlRoot()?.textContent ?? '').match(/\d+(?:\/\d+)?/g) ?? []

const press = (button: HTMLElement | null) => {
  expect(button, 'the step button must be rendered').not.toBeNull()
  act(() => {
    button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

const step = (arrow: string) => press(stepButton(arrow))

const pressKeyOn = (el: Element, key: string) => {
  act(() => {
    el.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }))
  })
}

const pinnedIds = () =>
  [...document.querySelectorAll<HTMLElement>('[data-task-id][data-pinned="true"]')].map(el => el.getAttribute('data-task-id'))

const focusedPaths = () =>
  [...document.querySelectorAll<SVGPathElement>('path[data-focused="true"]')].map(
    p => `${p.dataset.parent}>${p.dataset.child}`
  )

const lastScroll = () => scrolls[scrolls.length - 1]

const scrollLane = () => {
  const lane = document.querySelector('.hermes-kanban-columns')
  expect(lane, 'the board must render its lane').not.toBeNull()
  act(() => {
    lane!.dispatchEvent(new Event('scroll'))
  })
}

const requestedUrls = () => vi.mocked(fetch).mock.calls.map(([input]) => String(input))

describe('kanban dashboard plugin: navigation to off-screen linked cards', () => {
  // Targets are the cards at the other end of a drawn arrow.
  it('lists every member of the direct scope in one band on the hovered card', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))

    hoverAndDraw('t_c')

    expect(controlRoot(), 'two linked cards are off screen: the band must appear').not.toBeNull()
    expect(counter(), 'the band lists the three linked cards of the direct scope').toEqual(['3'])
  })

  it('lists a linked card that is beyond the lane window in the band of the hovered card', async () => {
    await open()
    setLaneWindow(350)

    hoverAndDraw('t_c')

    expect(controlRoot(), 'the right card is outside the lane window: the band must appear').not.toBeNull()
    expect(counter(), 'the three linked cards are listed, D beyond the window included').toEqual(['3'])
  })

  it('puts a card in the same column as the hovered card on the right side', async () => {
    await open(
      boardOf(
        [
          ['ready', ['t_a', 't_b']],
          ['running', ['t_c']]
        ],
        [['t_a', 't_b']]
      ),
      withRects({ t_b: BELOW(10) })
    )

    hoverAndDraw('t_a')

    expect(controlRoot(), 'a card in the same column is listed in the band').not.toBeNull()
    expect(counter(), 'one card in the same column is off screen').toEqual(['1'])
  })

  // Off screen is judged on the middle of the card, against the band and the lane window.
  it('counts a linked card above the visible band as off screen', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))

    hoverAndDraw('t_c')

    expect(counter(), 'the card above the band opens the list, which holds all three linked cards').toEqual(['3'])
  })

  it('counts a linked card below the visible band as off screen', async () => {
    await open(boardFixture(), withRects({ t_b: BELOW(10) }))

    hoverAndDraw('t_c')

    expect(counter(), 'the card below the band opens the list, which holds all three linked cards').toEqual(['3'])
  })

  it('keeps a card on screen while its middle is inside the band, even if its top edge is above it', async () => {
    // Top at -40, bottom at 60: the middle is at 10, inside the band that starts at 0.
    await open(boardFixture(), withRects({ t_a: { left: 10, top: -40, right: 110, bottom: 60 } }))

    hoverAndDraw('t_c')

    expect(controlRoot(), 'the middle of the card is visible, so it is not off screen: no left control').toBeNull()
  })

  it('uses the lane scroll window: a card left of the window is off screen, a card inside it is not', async () => {
    // The lane is scrolled by 400px: the window is 400..750 in content coordinates.
    // Viewport x = content x - 400. A at content 10 and B at content 10 are off to the left;
    // D at content 400 has its centre at 450, inside the window.
    await open(boardFixture(), withRects({ t_a: rect(-390, 10), t_b: rect(-390, 80), t_d: rect(0, 10) }))
    setLaneWindow(350, 400)

    hoverAndDraw('t_c')

    expect(counter(), 'the left cards outside the window open the list, D inside it is listed too').toEqual(['3'])
  })

  // The control itself.
  it('shows one band with two step buttons and a counter when targets are off screen on both sides', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))
    setLaneWindow(350)

    hoverAndDraw('t_c')

    expect(controlRoot(), 'the band must appear').not.toBeNull()
    expect(stepButton(UP), 'the band must have an up step button').not.toBeNull()
    expect(stepButton(DOWN), 'the band must have a down step button').not.toBeNull()
    expect(stepButton(UP)?.type, 'the up step must be type="button"').toBe('button')
    expect(stepButton(DOWN)?.type, 'the down step must be type="button"').toBe('button')
    expect(counter(), 'the band lists the three linked cards: A above, B and D on screen').toEqual(['3'])
  })

  it('shows no control when every linked card is on screen', async () => {
    await open()

    hoverAndDraw('t_c')

    expect(document.querySelectorAll('[data-kanban-edges-nav]').length, 'no linked card is off screen: no control at all').toBe(0)
  })

  it('shows no control on a card without links, even when another card has an off-screen link', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_d: BELOW(400) }))

    hoverAndDraw('t_e')

    expect(document.querySelectorAll('[data-kanban-edges-nav]').length, 'the unlinked card shows no control').toBe(0)
  })

  it('shows no control in dependency lines off mode', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }), { dependency_lines: 'off' })

    hoverAndDraw('t_c')

    expect(document.querySelectorAll('[data-kanban-edges-nav]').length, 'with lines off there is no navigation control').toBe(0)
  })

  // Reading order: linked cards sorted by column index, then by top. The source sits at its own
  // place in that order. Down walks forward, up walks back, with no wrap at either end.
  it('steps down through the reading order from the source, then stops with no wrap', async () => {
    await open(sideBoard(), sideRects({}))
    hoverAndDraw('t_s')

    // Reading order (column, then top): P (-300), S (300), O (2100), N (-300), F (2100).
    // S sits after P and before O, so the first down step goes to O.
    const expected: [string, string][] = [
      ['t_o', '2/4'],
      ['t_n', '3/4'],
      ['t_f', '4/4']
    ]
    for (const [id, position] of expected) {
      step(DOWN)
      expect(lastScroll()?.el, `the down step must select the card ${id}`).toBe(h.cardOf(id))
      expect(counter(), `the counter must read ${position} after selecting ${id}`).toEqual([position])
    }

    const before = scrolls.length
    expect(stepButton(DOWN)?.disabled, 'the down step is disabled on the last card: no wrap').toBe(true)
    step(DOWN)
    expect(scrolls.length, 'a press on the disabled down step scrolls nothing').toBe(before)
  })

  it('steps up from the source to the card before it, then stops at the first card with no wrap', async () => {
    await open(sideBoard(), sideRects({}))
    hoverAndDraw('t_s')

    step(UP)
    expect(lastScroll()?.el, 'the up step selects P, the card before the source').toBe(h.cardOf('t_p'))
    expect(counter(), 'the counter reads 1/4 on P').toEqual(['1/4'])

    const before = scrolls.length
    expect(stepButton(UP)?.disabled, 'the up step is disabled on the first card: no wrap').toBe(true)
    step(UP)
    expect(scrolls.length, 'a press on the disabled up step scrolls nothing').toBe(before)
  })

  it('steps up from the source through the cards before it, the lower one of the column first', async () => {
    // C has two parents and no child: nothing follows it in the reading order.
    await open(
      boardOf(
        [
          ['ready', ['t_a', 't_b']],
          ['running', ['t_c']]
        ],
        [
          ['t_a', 't_c'],
          ['t_b', 't_c']
        ]
      ),
      withRects({ t_a: ABOVE(10), t_b: BELOW(10) })
    )
    hoverAndDraw('t_c')

    // A and B are both read before C, so the down step has nothing after the source.
    expect(stepButton(DOWN)?.disabled, 'from the source the down step is disabled: no card follows it').toBe(true)

    step(UP)
    expect(lastScroll()?.el, 'the first up step selects B, the lower card of the column').toBe(h.cardOf('t_b'))
    expect(counter(), 'the counter reads 2/2 on B').toEqual(['2/2'])

    step(UP)
    expect(lastScroll()?.el, 'the second up step selects A, the upper card of the column').toBe(h.cardOf('t_a'))
    expect(counter(), 'the counter reads 1/2 on A').toEqual(['1/2'])
  })

  it('with one target, up selects it and both arrows then stop on it, with no wrap', async () => {
    // A feeds C, and C feeds nobody: one linked card.
    await open(
      boardOf(
        [
          ['ready', ['t_a']],
          ['running', ['t_c']]
        ],
        [['t_a', 't_c']]
      ),
      withRects({ t_a: ABOVE(10) })
    )
    hoverAndDraw('t_c')

    step(UP)

    expect(lastScroll()?.el, 'the up step selects A, the only target').toBe(h.cardOf('t_a'))
    expect(counter(), 'the counter reads 1/1 with a single target').toEqual(['1/1'])
    expect(stepButton(UP)?.disabled, 'the up step is disabled on the only target: no wrap').toBe(true)
    expect(stepButton(DOWN)?.disabled, 'the down step is disabled on the only target: no wrap').toBe(true)
  })

  it('stops at both ends of the list, with no wrap', async () => {
    // t_f is on screen: the band still holds it, with t_p, t_o and t_n in reading order.
    await open(sideBoard(), sideRects({ t_f: rect(400, 300) }))
    hoverAndDraw('t_s')

    expect(counter(), 'four targets are listed before any press').toEqual(['4'])
    step(UP)
    expect(lastScroll()?.el, 'the up step from the source selects the first of the four').toBe(h.cardOf('t_p'))
    step(DOWN)
    expect(lastScroll()?.el, 'the down step selects the second of the four').toBe(h.cardOf('t_o'))
    step(DOWN)
    expect(lastScroll()?.el, 'the down step selects the third of the four').toBe(h.cardOf('t_n'))
    step(DOWN)
    expect(lastScroll()?.el, 'the down step selects the last of the four').toBe(h.cardOf('t_f'))

    const before = scrolls.length
    expect(stepButton(DOWN)?.disabled, 'the down step is disabled after the last of the four: no wrap').toBe(true)
    step(DOWN)
    expect(scrolls.length, 'a press on the disabled down step scrolls nothing').toBe(before)
  })

  // A press pins the hovered card, selects the target and scrolls to it, without opening the card.
  it('pins the hovered card and scrolls the first target into view, centred and smooth', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')

    step(UP)

    expect(pinnedIds(), 'a press pins the hovered card, so it stays shown while the control is used').toEqual(['t_c'])
    expect(lastScroll()?.el, 'the first target must be scrolled into view').toBe(h.cardOf('t_b'))
    expect(lastScroll()?.options, 'the scroll must be centred on the block axis and nearest on the inline axis, smooth by default').toEqual({
      block: 'center',
      inline: 'nearest',
      behavior: 'smooth'
    })
  })

  it('does not open the detail of the card when a step button is pressed', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')

    step(DOWN)

    expect(document.querySelector('.hermes-kanban-drawer'), 'a press on a step button must not open the card drawer').toBeNull()
    expect(
      requestedUrls().filter(url => url.includes('/tasks/')),
      'a press on a step button must not request a task detail'
    ).toEqual([])
  })

  it('scrolls instantly when the user prefers reduced motion', async () => {
    reducedMotion = true
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')

    step(UP)

    expect(lastScroll()?.options, 'with prefers-reduced-motion the scroll must not be smooth').toEqual({
      block: 'center',
      inline: 'nearest',
      behavior: 'auto'
    })
  })

  // The list is frozen after the first press, until the pin is released or the board changes.
  it('keeps the list and its count when the targets come back on screen after the first press', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')
    step(UP)
    expect(counter(), 'after the first press the counter reads 2/3 on B, the lower card of the column').toEqual(['2/3'])

    h.setRects(withRects({}))
    scrollLane()
    h.nextFrame()

    expect(controlRoot(), 'the control must stay shown though no target is off screen now').not.toBeNull()
    expect(counter(), 'the list keeps its three cards: the count stays 2/3').toEqual(['2/3'])
  })

  it('resets the list to the whole scope when the pin is released', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')
    step(UP)

    // fixture fix: B stays off screen (architect amendment)
    h.setRects(withRects({ t_b: BELOW(10) }))
    scrollLane()
    h.nextFrame()
    expect(counter(), 'the count keeps 2/3 after the first card is back on screen').toEqual(['2/3'])

    h.pressKey('Escape')
    h.nextFrame()

    expect(pinnedIds(), 'Escape releases the pin').toEqual([])
    expect(counter(), 'released: the list resets to every member of the scope').toEqual(['3'])
    expect(focusedPaths(), 'the list reset clears the focused arrow').toEqual([])
  })

  it('resets the list when the board data is reloaded', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')
    step(UP)

    // fixture fix: B stays off screen (architect amendment)
    h.setRects(withRects({ t_b: BELOW(10) }))
    await h.refresh()

    expect(counter(), 'after a reload the list resets to the three members of the scope').toEqual(['3'])
  })

  // Counter and labels.
  it('shows the total alone until a card is selected, then the position over the total', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')

    expect(counter(), 'before any press the counter shows the total alone').toEqual(['3'])
    step(UP)
    expect(counter(), 'after the first step the counter reads 2/3 on B, the lower card of the column').toEqual(['2/3'])
  })

  // English labels, named by position, without a side.
  it('names the band and the step buttons in English, with the position', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')
    expect(controlRoot()?.getAttribute('aria-label'), 'the band group is named in English, without a side').toBe(
      'Linked cards off screen'
    )

    step(UP)

    expect(stepButton(UP)?.getAttribute('aria-label'), 'the previous button names its position').toBe(
      'Previous linked card (2 of 3)'
    )
    expect(stepButton(DOWN)?.getAttribute('aria-label'), 'the next button names its position').toBe(
      'Next linked card (2 of 3)'
    )
  })

  // A single focused arrow, moved by each press.
  it('marks only the arrow to the selected card as focused, and moves it with each press', async () => {
    await open(sideBoard(), sideRects({}))
    hoverAndDraw('t_s')

    step(DOWN)
    expect(focusedPaths(), 'the arrow from the hovered card to the selected card is the focused one').toEqual(['t_s>t_o'])

    step(DOWN)
    expect(focusedPaths(), 'the single focus moves to the arrow of the newly selected card').toEqual(['t_s>t_n'])
  })

  it('removes the focused mark when the pin is released', async () => {
    await open(sideBoard(), sideRects({}))
    hoverAndDraw('t_s')
    step(DOWN)
    expect(focusedPaths(), 'a press focuses the arrow of the selected card').toEqual(['t_s>t_o'])

    h.pressKey('Escape')
    h.nextFrame()

    expect(focusedPaths(), 'releasing the pin resets the cycle and removes the focused mark').toEqual([])
  })

  // A live board.
  it('no longer counts or selects a card removed from the board between two presses', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10), t_b: BELOW(10) }))
    hoverAndDraw('t_c')
    // A and B are both read before C, so the first step is up: it selects B.
    step(UP)

    h.setBoard(
      boardOf(
        [
          ['ready', ['t_a', 't_e']],
          ['running', ['t_c']],
          ['review', ['t_d']]
        ],
        [
          ['t_a', 't_c'],
          ['t_c', 't_d']
        ]
      )
    )
    await h.refresh()

    expect(h.cardOf('t_b'), 'the removed card must no longer be rendered').toBeNull()
    expect(counter(), 'the removed card is no longer counted').toEqual(['2'])
    step(UP)
    expect(lastScroll()?.el, 'the next press selects the card that is still there').toBe(h.cardOf('t_a'))
    expect(counter(), 'the counter reads 1/2 for the two remaining cards').toEqual(['1/2'])
  })

  it('hides the control when the last off-screen card is removed from the board', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))
    hoverAndDraw('t_c')
    step(DOWN)

    h.setBoard(
      boardOf(
        [
          ['ready', ['t_b', 't_e']],
          ['running', ['t_c']],
          ['review', ['t_d']]
        ],
        [
          ['t_b', 't_c'],
          ['t_c', 't_d']
        ]
      )
    )
    await h.refresh()

    expect(controlRoot(), 'no off-screen card is left on that side, so the control must go').toBeNull()
  })

  // Keyboard.
  it('makes the step buttons native buttons that Tab reaches', async () => {
    await open(sideBoard(), sideRects({}))
    hoverAndDraw('t_s')

    for (const arrow of [UP, DOWN]) {
      const button = stepButton(arrow)
      expect(button?.tagName, `the ${arrow} step must be a button element`).toBe('BUTTON')
      expect(button?.type, `the ${arrow} step must be type="button"`).toBe('button')
      expect(button?.disabled, `the ${arrow} step must not be disabled`).toBe(false)
      expect(button?.tabIndex, `the ${arrow} step must be in the tab order`).toBeGreaterThanOrEqual(0)
    }
  })

  it('pins no other card when P is pressed on a step button', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))
    hoverAndDraw('t_c')
    const button = stepButton(DOWN)
    expect(button, 'the down step button must be rendered').not.toBeNull()

    pressKeyOn(button!, 'p')

    expect(
      pinnedIds().filter(id => id !== 't_c'),
      'P on a step button must not pin a card other than the hovered one'
    ).toEqual([])
  })

  it('does not pin the hovered card when L is pressed on a step button', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))
    hoverAndDraw('t_c')
    const button = stepButton(DOWN)
    expect(button, 'the down step button must be rendered').not.toBeNull()

    pressKeyOn(button!, 'l')

    expect(pinnedIds(), 'L on a step button must not pin the hovered card t_c').toEqual([])
  })

  // A hover without press reads the geometry of its cluster on the frame, and nothing before it.
  it('reads the rectangles of the hovered cluster on the frame only, with off-screen targets present', async () => {
    await open(boardFixture(), withRects({ t_a: ABOVE(10) }))
    setLaneWindow(350)
    h.rectCalls.mockClear()

    h.hover('t_c')
    const readsBeforeFrame = h.rectCalls.mock.calls.filter(([el]) => el.closest('[data-task-id]') !== null)
    expect(readsBeforeFrame.length, 'a hover reads no card rectangle before its animation frame').toBe(0)

    h.nextFrame()
    const readIds = [
      ...new Set(
        h.rectCalls.mock.calls
          .map(([el]) => el.closest('[data-task-id]')?.getAttribute('data-task-id'))
          .filter((id): id is string => Boolean(id))
      )
    ].sort()
    expect(readIds, 'the frame reads the cards of the hovered cluster only, with no extra card for the controls').toEqual([
      't_a',
      't_b',
      't_c',
      't_d'
    ])
  })
})

// Pointer bridge between a card and its navigation control. The control sits in the edge layer, not in the card.
// Board: C (t_c) is linked to A (off screen, left) and D (right). G (t_g) and H (t_h) form another group, on screen.
const bridgeBoard = () =>
  boardOf(
    [
      ['ready', ['t_a', 't_g']],
      ['running', ['t_c']],
      ['review', ['t_d', 't_h']]
    ],
    [
      ['t_a', 't_c'],
      ['t_c', 't_d'],
      ['t_g', 't_h']
    ]
  )
const bridgeRects = withRects({ t_a: ABOVE(10), t_g: rect(10, 150), t_h: rect(400, 150) })

const cardEl = (id: string) => {
  const el = h.cardOf(id)
  expect(el, `the card ${id} must be rendered`).not.toBeNull()
  return el!
}
const downButton = () => {
  const button = stepButton(DOWN)
  expect(button, 'the left control must show its down step button').not.toBeNull()
  return button!
}
// A pointer move from one element to another: the browser fires mouseout on the first and mouseover on the second.
const moveBetween = (from: Element, to: Element | null) => {
  act(() => {
    from.dispatchEvent(new MouseEvent('mouseout', { bubbles: true, relatedTarget: to }))
    to?.dispatchEvent(new MouseEvent('mouseover', { bubbles: true, relatedTarget: from }))
  })
}
const bridgeSnapshot = () => ({
  traits: h.pathPairs(),
  control: controlRoot() !== null,
  counter: counter(),
  pinned: pinnedIds(),
  focused: focusedPaths()
})

describe('kanban dashboard plugin: pointer bridge between a card and its navigation control', () => {
  const openBridge = async () => {
    await open(bridgeBoard(), bridgeRects)
    hoverAndDraw('t_c')
    expect(controlRoot(), 'precondition: hovering C shows its left control').not.toBeNull()
    expect(h.pathPairs(), 'precondition: hovering C draws its two edges').toEqual(['t_a>t_c', 't_c>t_d'])
  }

  it('keeps the card lines and its control when the pointer moves from the card to its control', async () => {
    await openBridge()

    moveBetween(cardEl('t_c'), downButton())
    h.nextFrame()

    expect(h.pathPairs(), 'moving onto the control keeps the lines of C').toEqual(['t_a>t_c', 't_c>t_d'])
    expect(controlRoot(), 'moving onto the control keeps the control shown').not.toBeNull()
    expect(counter(), 'moving onto the control keeps the count and does not reset it').toEqual(['2'])
  })

  it('changes nothing when the pointer moves from the control back onto its card', async () => {
    await openBridge()
    moveBetween(cardEl('t_c'), downButton())
    h.nextFrame()
    const before = bridgeSnapshot()

    moveBetween(downButton(), cardEl('t_c'))
    h.nextFrame()

    expect(bridgeSnapshot(), 'moving from the control back onto C must change nothing').toEqual(before)
  })

  it('shows the group of another card when the pointer moves from the control to it', async () => {
    await openBridge()
    moveBetween(cardEl('t_c'), downButton())
    h.nextFrame()

    moveBetween(downButton(), cardEl('t_g'))
    h.nextFrame()

    expect(h.pathPairs(), 'leaving the control for G is an ordinary move: only the group of G is drawn').toEqual(['t_g>t_h'])
  })

  it('drops the lines of the card when the pointer leaves the control for empty space, if the card is not pinned', async () => {
    await openBridge()
    moveBetween(cardEl('t_c'), downButton())
    h.nextFrame()

    moveBetween(downButton(), null)
    h.nextFrame()

    expect(h.pathPairs(), 'leaving the control for empty space: no line remains, since C is not pinned').toEqual([])
    expect(pinnedIds(), 'the card was never pinned, so it stays unpinned').toEqual([])
  })

  it('places the control in the edge layer, outside any card', async () => {
    await openBridge()

    const control = controlRoot()
    expect(control?.closest('[data-task-id]'), 'the control must not be a descendant of a card').toBeNull()
    expect(control?.closest('[data-kanban-edges]'), 'the control must sit inside the edge layer').not.toBeNull()
  })
})
