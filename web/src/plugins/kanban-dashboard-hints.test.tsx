// @vitest-environment jsdom
/**
 * Visible help for the dependency lines: the keyboard hint in the legend, the tooltips and
 * `aria-keyshortcuts` of the pin and unpin controls, the tooltips of the off-screen arrows and
 * their counter, and the translated texts of those tooltips in every locale.
 *
 * Runs the REAL dashboard kanban plugin bundle through the shared harness. The assertions read
 * the DOM and the locale files only.
 */
import { resolve } from 'node:path'

import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { LOCALE_META } from '../i18n'
import { en } from '../i18n/en'
import { installKanbanHarness } from './kanban-dashboard-harness'

const I18N_DIR = resolve(__dirname, '../i18n')
const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

// The hint names the O key that returns to the source card, and the arrows that step through the order.
const HINT =
  'Hover a card and press P to pin its lines; G shows the whole group; ↑/↓ step through linked cards off screen; O returns to the source card; Esc releases the pin.'
const PIN_TIP = 'Pin the lines of this card (P)'
const UNPIN_TIP = 'Release the pin (P or Esc)'
const COUNT_TIP_BEFORE = '3 linked cards off screen'
const COUNT_TIP_AFTER = '3 of 3 linked cards off screen'

const UP = '\u2191'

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

const legend = () => document.querySelector<HTMLElement>('[data-kanban-edges-legend]')
const pinButton = (id: string) => h.cardOf(id)?.querySelector<HTMLButtonElement>('[data-kanban-edges-pin]') ?? null
const legendUnpin = () => legend()?.querySelector<HTMLButtonElement>('[data-kanban-edges-unpin]') ?? null
const controlRoot = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')
const counterOf = () => controlRoot()?.querySelector<HTMLElement>('.hermes-kanban-edges-nav-count') ?? null

// Every linked card sits above the source in reading order, so up is the step that moves: from the source it reaches the last one.
const stepUp = () => {
  const button = [...(controlRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])].find(
    b => b.textContent?.trim() === UP
  )
  expect(button, 'the up step button must be rendered').toBeDefined()
  act(() => {
    button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

describe('kanban dashboard plugin: keyboard hint in the legend', () => {
  it('shows the P and Esc hint as visible legend text, and the text is still there after a card is hovered', async () => {
    await open(leftBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })
    expect(legend()?.textContent ?? '', 'the legend must show the keyboard hint before any hover').toContain(HINT)

    hoverAndDraw('S')
    expect(legend()?.textContent ?? '', 'the keyboard hint must not depend on the hovered card').toContain(HINT)
  })
})

describe('kanban dashboard plugin: pin tooltip and key', () => {
  it('announces P as the key of the pin button on a card that is not pinned, with the pin tooltip', async () => {
    await open(leftBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })

    const pin = pinButton('S')
    expect(pin, 'the pin button must be rendered on the card').not.toBeNull()
    expect(pin!.getAttribute('aria-keyshortcuts'), 'the pin button must announce the P key').toBe('P')
    expect(pin!.getAttribute('title'), 'an unpinned card must explain the pin action with the P key').toBe(PIN_TIP)
  })

  it('explains the release action with P or Esc on a pinned card, and keeps the P key announced', async () => {
    await open(leftBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })
    hoverAndDraw('S')
    h.pressKey('p')
    h.nextFrame()

    const pin = pinButton('S')
    expect(pin!.getAttribute('aria-pressed'), 'precondition: S is pinned').toBe('true')
    expect(pin!.getAttribute('aria-keyshortcuts'), 'the pin button must still announce the P key when pinned').toBe('P')
    expect(pin!.getAttribute('title'), 'a pinned card must explain that P or Esc releases the pin').toBe(UNPIN_TIP)
  })
})

describe('kanban dashboard plugin: unpin tooltip and key in the legend', () => {
  it('gives the legend Unpin button the release tooltip and announces the Escape key', async () => {
    await open(leftBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })
    hoverAndDraw('S')
    h.pressKey('p')
    h.nextFrame()

    const unpin = legendUnpin()
    expect(unpin, 'a pinned card must show the Unpin button in the legend').not.toBeNull()
    expect(unpin!.getAttribute('title'), 'the Unpin button must explain the release with P or Esc').toBe(UNPIN_TIP)
    expect(unpin!.getAttribute('aria-keyshortcuts'), 'the Unpin button must announce the Escape key').toBe('Escape')
  })
})

describe('kanban dashboard plugin: arrow and counter tooltips', () => {
  it('gives each off-screen arrow a tooltip equal to its accessible name', async () => {
    await open(leftBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })
    hoverAndDraw('S')

    const buttons = [...(controlRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])]
    expect(buttons.length, 'the band must render its two arrows').toBe(2)
    for (const button of buttons) {
      const label = button.getAttribute('aria-label')
      expect(label, 'each arrow must keep its accessible name').toBeTruthy()
      expect(button.getAttribute('title'), `the arrow "${label}" must carry the same text as tooltip`).toBe(label)
    }
  })

  it('gives the counter a tooltip with the total before any selection, then with the position', async () => {
    await open(leftBoard(), { S: rect(1000, 300), Z: ABOVE(10), X1: ABOVE(400), X2: BELOW(400), U: rect(200, 300) })
    hoverAndDraw('S')

    expect(counterOf()?.getAttribute('title'), 'before any selection the counter tooltip gives the total').toBe(
      COUNT_TIP_BEFORE
    )

    stepUp()
    expect(counterOf()?.getAttribute('title'), 'after one step the counter tooltip gives the position and the total').toBe(
      COUNT_TIP_AFTER
    )
  })
})

describe('kanban dashboard plugin: hint and tooltip i18n keys', () => {
  const KEYS = ['dependencyKeysHint', 'dependencyPinTooltip', 'dependencyUnpinTooltip', 'dependencyNavCountTooltip'] as const
  const enKanban = en.kanban as unknown as Record<string, string>

  it('the English locale holds the four texts', () => {
    expect(enKanban.dependencyKeysHint, 'en: kanban.dependencyKeysHint must be the hint text').toBe(HINT)
    expect(enKanban.dependencyPinTooltip, 'en: kanban.dependencyPinTooltip must be the pin tooltip').toBe(PIN_TIP)
    expect(enKanban.dependencyUnpinTooltip, 'en: kanban.dependencyUnpinTooltip must be the release tooltip').toBe(UNPIN_TIP)
    expect(enKanban.dependencyNavCountTooltip, 'en: kanban.dependencyNavCountTooltip must keep the position and the total').toBe(
      '{pos} of {total} linked cards off screen'
    )
  })

  const locales = Object.keys(LOCALE_META).map(id => `${id}.ts`)

  it('finds at least one locale file', () => {
    expect(locales.length, 'web/src/i18n must contain locale files').toBeGreaterThan(0)
  })

  for (const file of locales) {
    it(`${file} exports non-empty texts for the four tooltip keys, translated unless it is the English file`, async () => {
      const mod = (await import(/* @vite-ignore */ resolve(I18N_DIR, file))) as Record<string, unknown>
      const translations = Object.values(mod).find(v => typeof v === 'object' && v !== null) as
        | Record<string, unknown>
        | undefined
      expect(translations, `${file} must export a translations object`).toBeDefined()
      const kanban = (translations!.kanban ?? {}) as Record<string, unknown>
      for (const key of KEYS) {
        const text = kanban[key]
        expect(typeof text === 'string' && text.trim().length > 0, `${file}: kanban.${key} must be a non-empty string`).toBe(true)
        if (file !== 'en.ts') {
          expect(text, `${file}: kanban.${key} must be translated, not the English text`).not.toBe(enKanban[key])
        }
      }
      expect(kanban.dependencyNavCountTooltip as string, `${file}: the counter tooltip must keep the {pos} and {total} placeholders`).toContain('{total}')
    })
  }
})
