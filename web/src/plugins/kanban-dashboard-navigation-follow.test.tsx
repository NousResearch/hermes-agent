// @vitest-environment jsdom
/**
 * Navigation follows the target card, inside a band of that card, with a way back to the source.
 * Navigation rules of the dashboard kanban plugin, on the REAL bundle (`plugins/kanban/dashboard/dist/index.js`).
 *
 * The assertions read the DOM only. jsdom has no layout engine and no stylesheet, so the real sizes,
 * the vertical stack and the pointer behaviour of the band are checked on the app, not here.
 */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { installKanbanHarness } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

const UP = '\u2191'
const DOWN = '\u2193'
const BAND_W = 28
const CARD_H = 50

// Off-screen cards: the lane band spans 0..2000 in content coordinates, so these sit outside it.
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

// The pinned source t_s sits in column 0, with t_r above and off screen, two columns right.
const oneRightBoard = () =>
  boardOf(
    [
      ['ready', ['t_s']],
      ['running', ['t_x']],
      ['review', ['t_r']]
    ],
    [['t_s', 't_r']]
  )

// The source t_a has two linked cards on its right: t_c above (column 1) and t_d below (column 2).
const twoRightBoard = () =>
  boardOf(
    [
      ['ready', ['t_a']],
      ['running', ['t_c']],
      ['review', ['t_d']]
    ],
    [
      ['t_a', 't_c'],
      ['t_a', 't_d']
    ]
  )

// Lane window: the plugin reads `clientWidth` and `scrollLeft` of the lane only.
const isLane = (el: Element) => el.classList.contains('hermes-kanban-columns')
let lane = { width: 2000, scroll: 0 }
let scrolls: { el: Element; options: unknown }[] = []
const originalScrollIntoView = Element.prototype.scrollIntoView
const originalMatchMedia = window.matchMedia

beforeEach(() => {
  scrolls = []
  lane = { width: 2000, scroll: 0 }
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
      return isLane(this) ? lane.width : 0
    }
  })
  Object.defineProperty(HTMLElement.prototype, 'scrollLeft', {
    configurable: true,
    get(this: HTMLElement) {
      return isLane(this) ? lane.scroll : 0
    },
    set() {
      // the lane scroll is set by `open`, never by the plugin
    }
  })
})

afterEach(() => {
  Element.prototype.scrollIntoView = originalScrollIntoView
  window.matchMedia = originalMatchMedia
  Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth')
  Reflect.deleteProperty(HTMLElement.prototype, 'scrollLeft')
})

// Rects are given in content coordinates; the harness takes them in viewport coordinates (minus the lane scroll).
async function open(board: unknown, rects: Record<string, Rect>, width = 2000, scroll = 0) {
  lane = { width, scroll }
  h.setConfig({ render_markdown: true })
  h.setBoard(board)
  h.setRects(
    Object.fromEntries(
      Object.entries(rects).map(([id, r]) => [id, { ...r, left: r.left - scroll, right: r.right - scroll }])
    )
  )
  await h.renderPlugin()
}

const bandRoot = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')
const bandsOnPage = () => document.querySelectorAll('[data-kanban-edges-nav]')
const backButton = () => bandRoot()?.querySelector<HTMLElement>('button.hermes-kanban-edges-nav-count') ?? null
const liveTexts = () =>
  [...document.querySelectorAll<HTMLElement>('[aria-live="polite"]')].map(el => el.textContent?.trim() ?? '')
const pinButton = (id: string) => h.cardOf(id)?.querySelector<HTMLButtonElement>('[data-kanban-edges-pin]') ?? null

const hoverAndDraw = (id: string) => {
  h.hover(id)
  h.nextFrame()
}

const pinAndDraw = (id: string) => {
  hoverAndDraw(id)
  h.pressKey('p')
  h.nextFrame()
}

const step = (arrow: string) => {
  const button = [...(bandRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])].find(
    b => b.textContent?.trim() === arrow
  )
  expect(button, `the ${arrow} step button must be rendered`).toBeDefined()
  act(() => {
    button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

const clickElement = (el: HTMLElement | null) => {
  expect(el, 'the element to click must be rendered').not.toBeNull()
  act(() => {
    el!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

describe('kanban dashboard plugin: the navigation band sits inside its card', () => {
  it('the band sits inside the card, flush with its right edge, and is 28 px wide', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')

    const frame = bandRoot()?.parentElement
    expect(bandRoot(), 'the band must be rendered for the pinned card').not.toBeNull()
    expect(frame?.getAttribute('x'), 'the band must start at the card right edge minus 28 px').toBe(String(110 - BAND_W))
    expect(frame?.getAttribute('width'), 'the band must be 28 px wide').toBe(String(BAND_W))
  })

  it('stays reachable when less than the band width of the card is visible', async () => {
    // The window is [100, 250] and the card [10, 110]: only 10 px of the card show, so the band stays in the window
    // at x=100 and overhangs the card by 18 px. That is the rule: reachable first, inside the card second.
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) }, 150, 100)
    pinAndDraw('t_s')

    expect(
      bandRoot()?.parentElement?.getAttribute('x'),
      'the band must stay reachable in the window at x=100 when less than 28 px of its card is visible'
    ).toBe('100')
  })

  it('the band spans the full height of the card it sits in', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')

    expect(bandRoot()?.parentElement?.getAttribute('height'), 'the band height must equal the card height').toBe(
      String(CARD_H)
    )
  })
})

describe('kanban dashboard plugin: the band holds the step controls in a fixed DOM order', () => {
  it('the band lists previous, counter, next, in that DOM order', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')

    const parts = [...(bandRoot()?.querySelectorAll<HTMLElement>('button, .hermes-kanban-edges-nav-count') ?? [])].map(
      el => (el.tagName === 'BUTTON' ? el.textContent?.trim() : 'counter')
    )
    expect(parts, 'the band must hold the previous button, then the counter, then the next button').toEqual([
      UP,
      'counter',
      DOWN
    ])
  })
})

describe('kanban dashboard plugin: after a step the band moves to the target card', () => {
  it('after a step, a single band sits on the target and none on the source', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')
    expect(bandRoot()?.getAttribute('data-nav-card'), 'before any step the band belongs to the source').toBe('t_s')

    step(DOWN)
    h.nextFrame()

    expect(bandsOnPage().length, 'after one step there is one band, on the target').toBe(1)
    expect(bandRoot()?.getAttribute('data-nav-card'), 'the band must be carried by the target card').toBe('t_r')
    expect(bandRoot()?.textContent, 'the counter gives the position of the target').toContain('1/1')
  })

  it('after a step the pin stays on the source', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')

    step(DOWN)
    h.nextFrame()

    expect(pinButton('t_s')?.getAttribute('aria-pressed'), 'the source must stay pinned after a step').toBe('true')
  })

  it('after a step the single live region announces the position and the target title', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')

    step(DOWN)
    h.nextFrame()

    expect(liveTexts(), 'the live region must announce "{pos} of {total}: {title}" of the target').toContain('1 of 1: t_r')
  })
})

describe('kanban dashboard plugin: the counter on a target is a way back to the source', () => {
  it('on a target the counter is a button named after the source, with its shortcut', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')
    expect(backButton(), 'on the source the counter is not a button').toBeNull()

    step(DOWN)
    h.nextFrame()

    const back = backButton()
    expect(back, 'on the target the counter is a button with aria-keyshortcuts').not.toBeNull()
    expect(back?.tagName, 'the back control must be a button element').toBe('BUTTON')
    expect(back?.getAttribute('aria-label'), 'the back button must name the source with its position').toBe(
      'Back to the source card: t_s (1 of 1)'
    )
    expect(back?.getAttribute('aria-keyshortcuts'), 'the back button must advertise the O shortcut').toBe('O')
  })

  it('a click on the back button scrolls to the source and puts the band back on it', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')
    step(DOWN)
    h.nextFrame()

    clickElement(backButton())
    h.nextFrame()

    const sourceScroll = scrolls.find(s => s.el === h.cardOf('t_s'))
    expect(sourceScroll, 'the source card must be scrolled into view').toBeDefined()
    expect(sourceScroll?.options, 'the source must be centred vertically, nearest horizontally, smoothly').toEqual({
      behavior: 'smooth',
      block: 'center',
      inline: 'nearest'
    })
    expect(bandRoot()?.getAttribute('data-nav-card'), 'the band must go back to the source').toBe('t_s')
    expect(backButton(), 'on the source the counter is no longer a button').toBeNull()
  })

  it('after a return, the next press of next goes back to the first card after the source', async () => {
    await open(twoRightBoard(), { t_a: rect(10, 300), t_c: ABOVE(210), t_d: BELOW(410) })
    pinAndDraw('t_a')
    step(DOWN)
    h.nextFrame()
    expect(bandRoot()?.textContent, 'precondition: the first step reads 1/2').toContain('1/2')

    clickElement(backButton())
    h.nextFrame()
    step(DOWN)
    h.nextFrame()

    expect(
      bandRoot()?.textContent,
      'a return resets the position: the next press of next goes to the first card after the source, 1/2'
    ).toContain('1/2')
  })
})

describe('kanban dashboard plugin: the return key', () => {
  it('the O key returns to the source after a step', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')
    step(DOWN)
    h.nextFrame()
    expect(bandRoot()?.getAttribute('data-nav-card'), 'precondition: after the step the band is on the target').toBe('t_r')

    h.pressKey('o')
    h.nextFrame()

    expect(bandRoot()?.getAttribute('data-nav-card'), 'the O key must bring the band back to the source').toBe('t_s')
  })

  it('the O key does nothing when no step is in progress', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')
    const before = bandRoot()?.textContent

    h.pressKey('o')
    h.nextFrame()

    expect(bandRoot()?.getAttribute('data-nav-card'), 'without a step the band stays on the source').toBe('t_s')
    expect(bandRoot()?.textContent, 'without a step the counter is unchanged').toBe(before)
  })
})

describe('kanban dashboard plugin: the band stays a control, not a card detail', () => {
  it('the band takes the pointer as soon as it is shown, without a hover on its card', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')
    h.leave('t_s')
    h.nextFrame()

    expect(
      bandRoot()?.hasAttribute('data-reach'),
      'the band of a pinned card that is no longer hovered must still take the pointer'
    ).toBe(true)
  })

  it('a click on a band button opens no card dialog, and the step still runs', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    pinAndDraw('t_s')
    h.leave('t_s')
    h.nextFrame()

    step(DOWN)
    h.nextFrame()

    expect(document.querySelector('[role="dialog"]'), 'a click on the band must not open a card dialog').toBeNull()
    expect(bandRoot()?.getAttribute('data-nav-card'), 'the step from an unhovered pinned card still runs').toBe('t_r')
  })
})

describe('kanban dashboard plugin: the legend names the return key', () => {
  it('the legend gives the O key with its meaning', async () => {
    await open(oneRightBoard(), { t_s: rect(10, 300), t_x: rect(210, 300), t_r: ABOVE(410) })
    hoverAndDraw('t_s')

    expect(
      document.querySelector('[data-kanban-edges-legend]')?.textContent ?? '',
      'the legend must give "O returns to the source card"'
    ).toContain('O returns to the source card')
  })
})
