// @vitest-environment jsdom
/**
 * The return key is not a typing key, on the REAL dashboard kanban plugin (`plugins/kanban/dashboard/dist/index.js`,
 * evaluated as-is in jsdom). O pressed in a text field, with a dialog open or with the lines off does nothing.
 * The new return texts exist, are translated and keep their parameters in every locale.
 */
import { readdirSync } from 'node:fs'
import { resolve } from 'node:path'

import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { af } from '../i18n/af'
import { ar } from '../i18n/ar'
import { de } from '../i18n/de'
import { en } from '../i18n/en'
import { es } from '../i18n/es'
import { fr } from '../i18n/fr'
import { ga } from '../i18n/ga'
import { hu } from '../i18n/hu'
import { it as itLocale } from '../i18n/it'
import { ja } from '../i18n/ja'
import { ko } from '../i18n/ko'
import { pt } from '../i18n/pt'
import { ru } from '../i18n/ru'
import { tr } from '../i18n/tr'
import { uk } from '../i18n/uk'
import { zh } from '../i18n/zh'
import { zhHant } from '../i18n/zh-hant'

import { installKanbanHarness } from './kanban-dashboard-harness'

const h = installKanbanHarness()

type Rect = { left: number; top: number; right: number; bottom: number }

const DOWN = '\u2193'

const rect = (left: number, top: number): Rect => ({ left, top, right: left + 100, bottom: top + 50 })
const ABOVE = (left: number) => rect(left, -300)

const SOURCE = 't_s'
const TARGET = 't_r'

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

// The pinned source t_s sits in column 0, with t_r above the band and two columns right.
const oneRightBoard = () =>
  boardOf(
    [
      ['ready', [SOURCE]],
      ['running', ['t_x']],
      ['review', [TARGET]]
    ],
    [[SOURCE, TARGET]]
  )

const isLane = (el: Element) => el.classList.contains('hermes-kanban-columns')
const originalScrollIntoView = Element.prototype.scrollIntoView
const originalMatchMedia = window.matchMedia
let scrolled: Element[] = []
const added: HTMLElement[] = []

beforeEach(() => {
  scrolled = []
  Element.prototype.scrollIntoView = function (this: Element) {
    scrolled.push(this)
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
      // the lane scroll is never changed by these cases
    }
  })
})

afterEach(() => {
  added.splice(0).forEach(el => el.remove())
  Element.prototype.scrollIntoView = originalScrollIntoView
  window.matchMedia = originalMatchMedia
  Reflect.deleteProperty(HTMLElement.prototype, 'clientWidth')
  Reflect.deleteProperty(HTMLElement.prototype, 'scrollLeft')
})

async function open(board: unknown, rects: Record<string, Rect>, lines: 'hover' | 'off' = 'hover') {
  h.setConfig({ render_markdown: true, dependency_lines: lines })
  h.setBoard(board)
  h.setRects(rects)
  await h.renderPlugin()
}

const controlRoot = () => document.querySelector<HTMLElement>('[data-kanban-edges-nav]')
const bandPosition = () => controlRoot()?.getAttribute('data-nav-card') ?? null
const scrolledSource = () => scrolled.some(el => (el as HTMLElement).dataset.taskId === SOURCE)

const pinAndDraw = (id: string) => {
  h.hover(id)
  h.nextFrame()
  h.pressKey('p')
  h.nextFrame()
}

const step = (arrow: string) => {
  const button = [...(controlRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])].find(
    b => b.textContent?.trim() === arrow
  )
  expect(button, `the ${arrow} step button must be rendered`).toBeDefined()
  act(() => {
    button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}

const press = (target: Element, key: string) => {
  act(() => {
    target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }))
  })
}

const mount = (tag: string) => {
  const el = document.createElement(tag)
  document.body.appendChild(el)
  added.push(el)
  return el
}

describe('kanban dashboard plugin: O typed in a text field does not return', () => {
  it('G1: O in a text field or a textarea leaves the band on the target and scrolls nothing to the source', async () => {
    await open(oneRightBoard(), { [SOURCE]: rect(10, 300), 't_x': rect(210, 300), [TARGET]: ABOVE(410) })
    pinAndDraw(SOURCE)
    step(DOWN)
    h.nextFrame()
    expect(bandPosition(), 'precondition: after the step the band is on the target').toBe(TARGET)

    press(mount('input'), 'o')
    h.nextFrame()
    expect(bandPosition(), 'O typed in a text field must not bring the band back').toBe(TARGET)

    press(mount('textarea'), 'o')
    h.nextFrame()
    expect(bandPosition(), 'O typed in a textarea must not bring the band back').toBe(TARGET)
    expect(scrolledSource(), 'O typed in a field must not scroll the source into view').toBe(false)
  })

  it('G1: the same O on the board, outside a field, does return (positive control)', async () => {
    await open(oneRightBoard(), { [SOURCE]: rect(10, 300), 't_x': rect(210, 300), [TARGET]: ABOVE(410) })
    pinAndDraw(SOURCE)
    step(DOWN)
    h.nextFrame()

    h.pressKey('o')
    h.nextFrame()
    expect(bandPosition(), 'O outside a field must bring the band back to the source').toBe(SOURCE)
  })
})

describe('kanban dashboard plugin: O with a dialog open does nothing', () => {
  it('G2: with a dialog open, O leaves the band on the target, and works again once the dialog is closed', async () => {
    await open(oneRightBoard(), { [SOURCE]: rect(10, 300), 't_x': rect(210, 300), [TARGET]: ABOVE(410) })
    pinAndDraw(SOURCE)
    step(DOWN)
    h.nextFrame()

    const dialog = mount('div')
    dialog.setAttribute('role', 'dialog')
    h.pressKey('o')
    h.nextFrame()
    expect(bandPosition(), 'with a dialog open, O must not bring the band back').toBe(TARGET)

    dialog.remove()
    h.pressKey('o')
    h.nextFrame()
    expect(bandPosition(), 'with the dialog closed, O brings the band back to the source').toBe(SOURCE)
  })
})

describe('kanban dashboard plugin: O with the lines off does nothing', () => {
  it('G3: with the lines off, O has no effect, scrolls nothing and raises no error', async () => {
    await open(oneRightBoard(), { [SOURCE]: rect(10, 300), 't_x': rect(210, 300), [TARGET]: ABOVE(410) }, 'off')
    expect(controlRoot(), 'with the lines off there is no band').toBeNull()

    expect(() => h.pressKey('o'), 'O with the lines off must not throw').not.toThrow()
    h.nextFrame()
    expect(scrolledSource(), 'O with the lines off must not scroll the source into view').toBe(false)
    expect(controlRoot(), 'O with the lines off must not show a band').toBeNull()
  })
})

// The locales of the dashboard: each file of web/src/i18n is listed here, and a new one fails the completeness check.
const LOCALES: Record<string, { kanban: Record<string, unknown> }> = {
  af,
  ar,
  de,
  en,
  es,
  fr,
  ga,
  hu,
  it: itLocale,
  ja,
  ko,
  pt,
  ru,
  tr,
  uk,
  zh,
  'zh-hant': zhHant
}

const NEW_KEYS = [
  'dependencyNavAnnounce',
  'dependencyNavBackLabel',
  'dependencyNavPrevLabel',
  'dependencyNavNextLabel',
  'dependencyNavGroupLabel',
  'dependencyNavCountTooltip',
  'dependencyNavTotalTooltip',
  'dependencyKeysHint'
]

// The English texts of the step keys, fixed by the spec: each key is checked against its rendered sample.
const STEP_EN: Record<string, string> = {
  dependencyNavPrevLabel: 'Previous linked card ({pos} of {total})',
  dependencyNavNextLabel: 'Next linked card ({pos} of {total})',
  dependencyNavGroupLabel: 'Linked cards off screen',
  dependencyNavCountTooltip: '{pos} of {total} linked cards off screen',
  dependencyNavTotalTooltip: '{total} linked cards off screen'
}

// Side words of the retired labels (left and right, in every locale): no text may name a side any more.
const SIDE_WORDS = ['left', 'right', '左', '右']

describe('kanban dashboard plugin: the return and step texts are translated in every locale', () => {
  it('every web locale file is covered by the case list', () => {
    const files = readdirSync(resolve(__dirname, '../i18n'))
      .filter(name => name.endsWith('.ts') && !['index.ts', 'types.ts', 'define-locale.ts'].includes(name))
      .map(name => name.replace(/\.ts$/, ''))
      .sort()
    expect(Object.keys(LOCALES).sort(), 'every web/src/i18n locale file must be listed here').toEqual(files)
  })

  for (const locale of Object.keys(LOCALES)) {
    it(`G5 (${locale}): every new return key is present, non-empty, keeps its parameters and is translated`, () => {
      const bundle = LOCALES[locale]
      const english = en.kanban as Record<string, unknown>

      for (const key of NEW_KEYS) {
        const text = bundle.kanban[key]
        const reference = english[key] as string

        expect(typeof text, `${locale}: ${key} must be a string`).toBe('string')
        expect(String(text).trim().length, `${locale}: ${key} must not be empty`).toBeGreaterThan(0)

        for (const param of reference.match(/\{\w+\}/g) ?? []) {
          expect(text as string, `${locale}: ${key} must keep the parameter ${param}`).toContain(param)
        }

        expect(String(text), `${locale}: ${key} must not name a side`).not.toContain('{side}')
        for (const word of SIDE_WORDS) {
          expect(String(text).toLowerCase(), `${locale}: ${key} must not name a side (${word})`).not.toContain(word)
        }

        if (locale === 'en' && key in STEP_EN) {
          expect(text, `en: ${key} must be the English text of the spec`).toBe(STEP_EN[key])
        }

        if (locale !== 'en') {
          expect(text, `${locale}: ${key} must differ from the English text`).not.toBe(reference)
        }
      }
    })
  }
})
