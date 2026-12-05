/**
 * The return key is not a typing key: pressed in a text field, with a dialog open or with the lines off,
 * it does nothing, and a rebound key follows the same rule. The return and step texts exist in every locale.
 * Desktop board, on the REAL board: only the kanban REST layer is mocked. The assertions read the DOM only.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { resetBinding, setBinding } from '@/store/keybinds'

import * as KanbanApi from './api'
import { ABOVE, boardOf, DOWN, installNavHarness, scope } from './board-dependency-navigation-test-utils'
import { KANBAN_LOCALES } from './i18n'

const fixture = vi.hoisted(() => ({ board: null as unknown }))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 3 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => fixture.board),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  fetchTask: vi.fn(async () => null)
}))

const h = installNavHarness(board => {
  fixture.board = board
})

const RETURN_ACTION = 'kanban.returnToDependencySource'
const SOURCE = 't_s'
const TARGET = 't_r'

// The pinned source t_s sits in column 0, with t_r above the band and two columns right.
const oneRightBoard = () =>
  boardOf(
    [
      ['ready', ['t_s']],
      ['running', ['t_x']],
      ['review', ['t_r']]
    ],
    [[SOURCE, TARGET]]
  )

const bandPosition = () => h.bandRoot()?.getAttribute('data-nav-card') ?? null

const pinAndDraw = (id: string) => {
  h.hoverAndDraw(id)
  h.pressKey('p')
  h.nextFrame()
}

const press = (target: Element, key: string) => {
  target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }))
}

const scrolledSource = (spy: { mock: { contexts: unknown[] } }) =>
  spy.mock.contexts.some(el => (el as HTMLElement).dataset?.taskId === SOURCE)

// Elements added to the page by a test, removed after it.
const added: HTMLElement[] = []
const mount = (tag: string, attrs: Record<string, string> = {}) => {
  const el = scope().ownerDocument.createElement(tag)
  Object.entries(attrs).forEach(([name, value]) => el.setAttribute(name, value))
  scope().appendChild(el)
  added.push(el)
  return el
}

afterEach(() => {
  added.splice(0).forEach(el => el.remove())
  resetBinding(RETURN_ACTION)
})

describe('kanban desktop board: O typed in a text field does not return', () => {
  it('O in a text field or a textarea leaves the band on the target and scrolls nothing to the source', async () => {
    await h.open(oneRightBoard(), { [TARGET]: ABOVE })
    pinAndDraw(SOURCE)
    h.bandStep(DOWN)
    h.nextFrame()
    expect(bandPosition(), 'precondition: after the step the band is on the target').toBe(TARGET)

    const scrollSpy = vi.spyOn(Element.prototype, 'scrollIntoView')
    press(mount('input'), 'o')
    h.nextFrame()
    expect(bandPosition(), 'O typed in a text field must not bring the band back').toBe(TARGET)

    press(mount('textarea'), 'o')
    h.nextFrame()
    expect(bandPosition(), 'O typed in a textarea must not bring the band back').toBe(TARGET)
    expect(scrolledSource(scrollSpy), 'O typed in a field must not scroll the source into view').toBe(false)
  })

  it('the same O on the board, outside a field, does return (positive control)', async () => {
    await h.open(oneRightBoard(), { [TARGET]: ABOVE })
    pinAndDraw(SOURCE)
    h.bandStep(DOWN)
    h.nextFrame()

    h.pressKey('o')
    h.nextFrame()
    expect(bandPosition(), 'O outside a field must bring the band back to the source').toBe(SOURCE)
  })
})

describe('kanban desktop board: O with a dialog open does nothing', () => {
  it('with a dialog open, O leaves the band on the target, and works again once the dialog is closed', async () => {
    await h.open(oneRightBoard(), { [TARGET]: ABOVE })
    pinAndDraw(SOURCE)
    h.bandStep(DOWN)
    h.nextFrame()

    const dialog = mount('div', { role: 'dialog' })
    h.pressKey('o')
    h.nextFrame()
    expect(bandPosition(), 'with a dialog open, O must not bring the band back').toBe(TARGET)

    dialog.remove()
    h.pressKey('o')
    h.nextFrame()
    expect(bandPosition(), 'with the dialog closed, O brings the band back to the source').toBe(SOURCE)
  })
})

describe('kanban desktop board: O with the lines off does nothing', () => {
  it('with the lines switched off mid-step, O has no effect and raises no error', async () => {
    await h.open(oneRightBoard(), { [TARGET]: ABOVE })
    pinAndDraw(SOURCE)
    h.bandStep(DOWN)
    h.nextFrame()

    const scrollSpy = vi.spyOn(Element.prototype, 'scrollIntoView')
    KanbanApi.$dependencyLines.set('off')
    h.nextFrame()
    expect(() => h.pressKey('o'), 'O with the lines off must not throw').not.toThrow()
    h.nextFrame()
    expect(scrolledSource(scrollSpy), 'O with the lines off must not scroll the source into view').toBe(false)

    KanbanApi.$dependencyLines.set('hover')
    h.nextFrame()
    expect(bandPosition(), 'O with the lines off must leave the band on the target').toBe(TARGET)
  })
})

describe('kanban desktop board: a rebound return key follows the same guard', () => {
  it('once rebound to K, K does not return while typing in a field, and returns elsewhere', async () => {
    setBinding(RETURN_ACTION, ['k'])
    await h.open(oneRightBoard(), { [TARGET]: ABOVE })
    pinAndDraw(SOURCE)
    h.bandStep(DOWN)
    h.nextFrame()

    press(mount('input'), 'k')
    h.nextFrame()
    expect(bandPosition(), 'the rebound key typed in a text field must not bring the band back').toBe(TARGET)

    h.pressKey('k')
    h.nextFrame()
    expect(bandPosition(), 'the rebound key outside a field must bring the band back to the source').toBe(SOURCE)
  })
})

describe('kanban desktop board: the return and step texts are translated in every locale', () => {
  // Sample values for the parameters, chosen so that each one can be found in the rendered text.
  const SAMPLE = {
    source: 'SourceCardX',
    pos: 3,
    total: 7,
    title: 'TargetCardX',
    key: 'KeyX',
    prev: 'PrevKeyX',
    next: 'NextKeyX'
  }
  const NEW_KEYS: Record<string, unknown[]> = {
    dependencyNavAnnounce: [SAMPLE.pos, SAMPLE.total, SAMPLE.title],
    dependencyNavBackLabel: [SAMPLE.source, SAMPLE.pos, SAMPLE.total],
    dependencyReturnKeysHelp: [SAMPLE.key],
    dependencyReturnShortcutLabel: [],
    dependencyNavPrevLabel: [SAMPLE.pos, SAMPLE.total],
    dependencyNavNextLabel: [SAMPLE.pos, SAMPLE.total],
    dependencyNavGroupLabel: [],
    dependencyNavTotalTip: [SAMPLE.total],
    dependencyNavPositionTip: [SAMPLE.pos, SAMPLE.total],
    dependencyStepKeysHelp: [SAMPLE.prev, SAMPLE.next]
  }

  // The English texts of the step keys, fixed by the spec: the functions are called, never the source read.
  const STEP_EN: Record<string, string> = {
    dependencyNavPrevLabel: 'Previous linked card (3 of 7)',
    dependencyNavNextLabel: 'Next linked card (3 of 7)',
    dependencyNavGroupLabel: 'Linked cards off screen',
    dependencyNavTotalTip: '7 linked cards off screen',
    dependencyNavPositionTip: '3 of 7 linked cards off screen',
    dependencyStepKeysHelp: 'PrevKeyX/NextKeyX: step through linked cards off screen'
  }

  // Side words of the retired labels (left and right, in every locale): no text may name a side any more.
  const SIDE_WORDS = ['left', 'right', '左', '右']

  const render = (value: unknown, args: unknown[]): unknown =>
    typeof value === 'function' ? (value as (...a: unknown[]) => unknown)(...args) : value

  const en = KANBAN_LOCALES.en as Record<string, unknown>

  for (const locale of Object.keys(KANBAN_LOCALES)) {
    it(`${locale}: every new key is present, non-empty, keeps its parameters, names no side and is translated`, () => {
      const bundle = KANBAN_LOCALES[locale as keyof typeof KANBAN_LOCALES] as Record<string, unknown> | undefined
      expect(bundle, `the ${locale} bundle must be registered`).toBeDefined()

      for (const [key, args] of Object.entries(NEW_KEYS)) {
        const text = render(bundle?.[key], args)
        const english = render(en[key], args)

        expect(typeof text, `${locale}: ${key} must be a string`).toBe('string')
        expect(String(text).trim().length, `${locale}: ${key} must not be empty`).toBeGreaterThan(0)

        for (const arg of args) {
          expect(String(text), `${locale}: ${key} must keep the parameter ${String(arg)}`).toContain(String(arg))
        }

        for (const word of SIDE_WORDS) {
          expect(String(text).toLowerCase(), `${locale}: ${key} must not name a side (${word})`).not.toContain(word)
        }

        if (locale !== 'en') {
          expect(text, `${locale}: ${key} must differ from the English text`).not.toBe(english)
        }
      }
    })
  }

  it('the English step texts are the ones the spec fixes, with the position and the total', () => {
    for (const [key, expected] of Object.entries(STEP_EN)) {
      expect(render(en[key], NEW_KEYS[key]!), `en: ${key} must read as the spec`).toBe(expected)
    }
  })
})
